//! Install Seatbelt before importing a reader. Resolve the interface at use time so an
//! unavailable sandbox cannot prevent the application's other native services from loading.
use std::ffi::{CStr, CString};
use std::io;
use std::path::PathBuf;
use std::ptr;

use libc::{c_char, c_int, c_void};
use pyo3::prelude::*;

type Init = unsafe extern "C" fn(*const c_char, u64, *const *const c_char, *mut *mut c_char) -> c_int;
type FreeError = unsafe extern "C" fn(*mut c_char);

struct Library(*mut c_void);

impl Drop for Library {
    fn drop(&mut self) {
        unsafe { libc::dlclose(self.0) };
    }
}

impl Library {
    fn symbol(&self, name: &CStr) -> io::Result<*mut c_void> {
        let pointer = unsafe { libc::dlsym(self.0, name.as_ptr()) };
        if pointer.is_null() {
            Err(io::Error::other(format!("missing macOS sandbox interface {name:?}")))
        } else {
            Ok(pointer)
        }
    }
}

#[pyfunction]
fn seal_macos_decoder(roots: Vec<PathBuf>) -> io::Result<()> {
    let handle = unsafe { libc::dlopen(c"/usr/lib/libsandbox.1.dylib".as_ptr(), libc::RTLD_NOW | libc::RTLD_LOCAL) };
    if handle.is_null() {
        return Err(io::Error::other("macOS sandbox library unavailable"));
    }
    let library = Library(handle);
    let init: Init = unsafe { std::mem::transmute(library.symbol(c"sandbox_init_with_parameters")?) };
    let free: FreeError = unsafe { std::mem::transmute(library.symbol(c"sandbox_free_error")?) };
    let mut readable = String::from(
        "(subpath \"/usr/lib\") (subpath \"/System/Library/Frameworks\") \
         (subpath \"/System/Library/PrivateFrameworks\") (subpath \"/System/Library/dyld\")",
    );
    let mut parameters = Vec::new();
    for (i, root) in roots.iter().enumerate() {
        if !root.is_absolute() || root.parent().is_none() {
            return Err(io::Error::other("decoder requires an absolute runtime path below root"));
        }
        let key = format!("R{i}");
        readable.push_str(&format!(" (subpath (param \"{key}\"))"));
        parameters.push(CString::new(key)?);
        parameters.push(CString::new(root.as_os_str().as_encoded_bytes())?);
    }
    // Decoding reads two things outside these folders that it does not need: OpenSSL's configuration
    // file, when OpenSSL first starts, and a listing of the interpreter's own folder. Both fail quietly.
    let interpreter = std::env::current_exe()?.canonicalize()?;
    let folder = interpreter.parent().ok_or_else(|| io::Error::other("decoder interpreter has no folder"))?;
    parameters.push(CString::new("BIN")?);
    parameters.push(CString::new(folder.as_os_str().as_encoded_bytes())?);
    let quiet = "(literal \"/private/etc/ssl/openssl.cnf\") (literal (param \"BIN\"))";
    // What a hostile document could exploit is killed, so its denial survives a library catching or
    // clearing EACCES: reading outside these folders, writing, network and new processes. A SIGKILL
    // leaves no authoritative file result; the parent cannot distinguish it from an external kill.
    // Any other refusal is quiet: macOS's own sandbox call and loader make harmless ones, such as
    // existence checks and preference or service lookups, which a kill on every refusal made fatal
    // before the seal returned. Each kill rule leaves out what an allow rule admits, so no request
    // matches both and the profile never depends on which of two matching rules wins.
    let helper = "(literal \"/dev/dtracehelper\")";
    let profile = CString::new(format!(
        "(version 1)
(deny default)
(allow process-info* (target self))
(allow signal (target self))
(allow sysctl-read)
(allow file-read* file-test-existence file-map-executable {readable})
(allow file-read-data file-write-data file-ioctl {helper})
(deny file-read-data (require-not (require-any {readable} {helper} {quiet})) (with send-signal SIGKILL))
(deny file-write* (require-not {helper}) (with send-signal SIGKILL))
(deny network* process-exec* process-fork (with send-signal SIGKILL))
"
    ))?;
    let mut pointers: Vec<_> = parameters.iter().map(|value| value.as_ptr()).collect();
    pointers.push(ptr::null());
    let mut error = ptr::null_mut();
    let status = unsafe { init(profile.as_ptr(), 0, pointers.as_ptr(), &mut error) };
    let message = if error.is_null() {
        String::from("macOS refused the decoder sandbox")
    } else {
        let message = unsafe { CStr::from_ptr(error) }.to_string_lossy().into_owned();
        unsafe { free(error) };
        message
    };
    if status == 0 { Ok(()) } else { Err(io::Error::other(message)) }
}

pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_function(wrap_pyfunction!(seal_macos_decoder, module)?)
}
