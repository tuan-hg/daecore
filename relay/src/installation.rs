//! The trusted host registration supplies the base interpreter and its pin.
//! Only the build can choose the launcher bytes. Neither comes from project
//! files, PATH, an environment override or the rotating daemon runtime.
use crate::{
    custody::{installation_file, interpreter_file},
    http::hex,
    wire::{DIGEST, LAUNCHER_SIZE, PACKED_DIGEST},
};
use aws_lc_rs::digest::{Context, SHA256};
use serde_json::Value;
use std::{
    env,
    fs::File,
    io::{Read, Write},
    path::{Component, Path, PathBuf},
    process::{Command, Stdio},
    time::Duration,
};

pub struct Installation {
    python: PathBuf,
    python_sha256: String,
    launcher: PathBuf,
    managed: Option<(PathBuf, File)>,
    pub console: Option<String>,
}

impl Installation {
    pub fn from_host() -> Option<(Self, Value)> {
        let mut args = env::args_os().skip(1).peekable();
        if args.peek()? == "--managed" {
            args.next()?;
            let root = PathBuf::from(args.next()?);
            let console = match args.next() {
                Some(flag) if flag == "--console" => Some(args.next()?.into_string().ok()?),
                None => None,
                _ => return None,
            };
            if args.next().is_some() || !local(&root) {
                return None;
            }
            let entry = crate::managed::load(&root)?;
            return Self::load(
                entry.python,
                entry.python_sha256,
                entry.launcher,
                Some((root, entry.pin)),
                console,
            );
        }
        let mut value = |name: &str| {
            if args.next()? != name {
                return None;
            }
            args.next()
        };
        let python = PathBuf::from(value("--python")?);
        let python_sha256 = value("--python-sha256")?.into_string().ok()?;
        let launcher = PathBuf::from(value("--launcher")?);
        if args.next().is_some() {
            return None;
        }
        Self::load(python, python_sha256, launcher, None, None)
    }

    fn load(
        python: PathBuf,
        python_sha256: String,
        launcher: PathBuf,
        managed: Option<(PathBuf, File)>,
        console: Option<String>,
    ) -> Option<(Self, Value)> {
        if !local(&python) || !local(&launcher) || python_sha256.len() != 64 {
            return None;
        }
        #[cfg(windows)]
        if !python.file_name()?.eq_ignore_ascii_case("pythonw.exe") {
            return None;
        }
        let installation = Self {
            python,
            python_sha256,
            launcher,
            managed,
            console,
        };
        let plan = installation.plan()?;
        Some((installation, plan))
    }

    /// No program is installed here, so every start fails at once.
    #[cfg(test)]
    pub fn missing() -> Self {
        Self {
            python: PathBuf::new(),
            python_sha256: String::new(),
            launcher: PathBuf::new(),
            managed: None,
            console: None,
        }
    }

    pub fn plan(&self) -> Option<Value> {
        let plan = self.helper("plan", Duration::ZERO)?;
        if let Some(expected) = &self.console
            && plan["endpoint"].as_str()? != expected
        {
            return None;
        }
        Some(plan)
    }

    pub fn start(&self, budget: Duration) -> bool {
        self.helper("start", budget).is_some_and(|v| v == true)
    }

    fn helper(&self, op: &str, timeout: Duration) -> Option<Value> {
        let _held = self.verify()?;
        let mut command = Command::new(&self.python);
        #[cfg(windows)]
        {
            use std::os::windows::process::CommandExt;
            command.creation_flags(0x08000000);
        }
        let mut child = command
            .args(["-I", "-S", "-c", include_str!("../bootstrap.py")])
            .arg(&self.launcher)
            .env_remove("__PYVENV_LAUNCHER__")
            .args([
                DIGEST,
                op,
                &timeout.as_secs_f64().to_string(),
                PACKED_DIGEST,
            ])
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::inherit())
            .spawn()
            .ok()?;
        let packed = include_bytes!(concat!(env!("OUT_DIR"), "/launcher.bin"));
        let sent = child.stdin.take()?.write_all(packed);
        let result = child.wait_with_output().ok()?;
        if sent.is_err() || !result.status.success() {
            return None;
        }
        serde_json::from_slice(&result.stdout).ok()
    }

    // Reopen on recovery too. On Windows hold both files against replacement
    // through helper exit: the job broker may need to open the launcher again.
    fn verify(&self) -> Option<Vec<File>> {
        let (mut held, launcher) = installation_file(&self.launcher)?;
        if launcher.metadata().ok()?.len() != LAUNCHER_SIZE {
            return None;
        }
        let root = self.managed.as_ref().map(|(root, _)| root.as_path());
        let (directories, mut python) = interpreter_file(&self.python, root)?;
        if file_hash(&mut python)? != self.python_sha256 {
            return None;
        }
        held.extend(directories);
        held.extend([python, launcher]);
        Some(held)
    }
}

pub fn file_hash(file: &mut File) -> Option<String> {
    let mut check = Context::new(&SHA256);
    let mut buffer = [0; 32768];
    loop {
        let count = file.read(&mut buffer).ok()?;
        if count == 0 {
            return Some(hex(check.finish().as_ref()));
        }
        check.update(&buffer[..count]);
    }
}

fn local(path: &Path) -> bool {
    #[cfg(windows)]
    if !matches!(path.components().next(), Some(Component::Prefix(p)) if matches!(p.kind(), std::path::Prefix::Disk(_)))
    {
        return false;
    }
    path.is_absolute() && !path.components().any(|part| part == Component::ParentDir)
}
