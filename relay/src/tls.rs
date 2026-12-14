//! The service has a self-signed, per-run Ed25519 leaf without a DNS SAN.
//! Authenticate that exact leaf, its validity and its TLS handshake signature.
use crate::launch::Peer;
use rustls::{
    ClientConfig, ClientConnection, DigitallySignedStruct, Error, RootCertStore, SignatureScheme,
    StreamOwned,
    client::{
        danger::{HandshakeSignatureValid, ServerCertVerified, ServerCertVerifier},
        verify_server_cert_signed_by_trust_anchor,
    },
    crypto::{WebPkiSupportedAlgorithms, aws_lc_rs::default_provider, verify_tls13_signature},
    pki_types::{CertificateDer, ServerName, UnixTime, pem::PemObject},
    server::ParsedCertificate,
};
use std::{
    io::{self, Read, Write},
    net::{Shutdown, TcpStream, ToSocketAddrs},
    sync::{Arc, Mutex},
    time::{Duration, Instant},
};

#[derive(Debug)]
struct Pin {
    leaf: CertificateDer<'static>,
    roots: RootCertStore,
    algorithms: WebPkiSupportedAlgorithms,
}
impl ServerCertVerifier for Pin {
    fn verify_server_cert(
        &self,
        leaf: &CertificateDer<'_>,
        chain: &[CertificateDer<'_>],
        _: &ServerName<'_>,
        _: &[u8],
        now: UnixTime,
    ) -> Result<ServerCertVerified, Error> {
        if leaf != &self.leaf || !chain.is_empty() {
            return Err(Error::General("unexpected local certificate".into()));
        }
        verify_server_cert_signed_by_trust_anchor(
            &ParsedCertificate::try_from(leaf)?,
            &self.roots,
            chain,
            now,
            self.algorithms.all,
        )?;
        Ok(ServerCertVerified::assertion())
    }
    fn verify_tls12_signature(
        &self,
        _: &[u8],
        _: &CertificateDer<'_>,
        _: &DigitallySignedStruct,
    ) -> Result<HandshakeSignatureValid, Error> {
        Err(Error::General("TLS 1.3 required".into()))
    }
    fn verify_tls13_signature(
        &self,
        msg: &[u8],
        cert: &CertificateDer<'_>,
        sig: &DigitallySignedStruct,
    ) -> Result<HandshakeSignatureValid, Error> {
        verify_tls13_signature(msg, cert, sig, &self.algorithms)
    }
    fn supported_verify_schemes(&self) -> Vec<SignatureScheme> {
        vec![SignatureScheme::ED25519]
    }
}

#[derive(Default)]
pub struct Cancel(Mutex<(bool, Option<TcpStream>)>);
impl Cancel {
    pub fn stop(&self) {
        let mut guard = self.0.lock().unwrap();
        guard.0 = true;
        if let Some(socket) = guard.1.take() {
            let _ = socket.shutdown(Shutdown::Both);
        }
    }
    pub fn stopped(&self) -> bool {
        self.0.lock().unwrap().0
    }
    fn bind(&self, socket: &TcpStream) -> Option<()> {
        let mut guard = self.0.lock().unwrap();
        if guard.0 {
            return None;
        }
        guard.1 = Some(socket.try_clone().ok()?);
        Some(())
    }
    pub fn clear(&self) {
        self.0.lock().unwrap().1 = None
    }
}

pub struct TimedSocket(TcpStream, Instant);
pub type Stream = StreamOwned<ClientConnection, TimedSocket>;

impl TimedSocket {
    pub fn prepare(&mut self, deadline: Instant, cancel: Option<&Cancel>) -> Option<()> {
        self.1 = deadline;
        if let Some(cancel) = cancel {
            cancel.bind(&self.0)?;
        }
        Some(())
    }
}
fn remaining(end: Instant) -> io::Result<Duration> {
    end.checked_duration_since(Instant::now())
        .filter(|d| !d.is_zero())
        .ok_or(io::ErrorKind::TimedOut.into())
}
impl Read for TimedSocket {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        self.0.set_read_timeout(Some(remaining(self.1)?))?;
        self.0.read(buf)
    }
}
impl Write for TimedSocket {
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        self.0.set_write_timeout(Some(remaining(self.1)?))?;
        self.0.write(buf)
    }
    fn flush(&mut self) -> io::Result<()> {
        self.0.flush()
    }
}

pub fn connect(
    peer: &Peer,
    deadline: Instant,
    cancel: Option<&Cancel>,
) -> Option<StreamOwned<ClientConnection, TimedSocket>> {
    let leaf = CertificateDer::from_pem_slice(peer.pin.as_bytes()).ok()?;
    let mut roots = RootCertStore::empty();
    roots.add(leaf.clone()).ok()?;
    let provider = default_provider();
    let pin = Pin {
        leaf,
        roots,
        algorithms: provider.signature_verification_algorithms,
    };
    let config = ClientConfig::builder_with_provider(Arc::new(provider))
        .with_protocol_versions(&[&rustls::version::TLS13])
        .ok()?
        .dangerous()
        .with_custom_certificate_verifier(Arc::new(pin))
        .with_no_client_auth();
    let name = ServerName::try_from(peer.host.clone()).ok()?;
    let mut client = ClientConnection::new(Arc::new(config), name).ok()?;
    let socket = (peer.host.as_str(), peer.port)
        .to_socket_addrs()
        .ok()?
        .find_map(|addr| TcpStream::connect_timeout(&addr, remaining(deadline).ok()?).ok())?;
    socket.set_nodelay(true).ok()?;
    if let Some(cancel) = cancel {
        cancel.bind(&socket)?
    }
    let mut io = TimedSocket(socket, deadline);
    while client.is_handshaking() {
        client.complete_io(&mut io).ok()?;
    }
    Some(StreamOwned::new(client, io))
}
