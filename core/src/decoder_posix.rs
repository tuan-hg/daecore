//! Construct the isolated interpreter launch. CPython's POSIX subprocess implementation owns
//! fork/exec, close_fds, the exec-error pipe and waitpid. The parent supplies its Popen owner type.
use std::io;
use std::path::PathBuf;

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList, PyType};

#[pyfunction]
fn spawn_posix_decoder<'py>(
    py: Python<'py>,
    owner: &Bound<'py, PyType>,
    base: PathBuf,
    entry: PathBuf,
    libraries: Vec<PathBuf>,
) -> PyResult<Bound<'py, PyAny>> {
    if !base.is_absolute() || !entry.is_absolute() || libraries.iter().any(|p| !p.is_absolute()) {
        return Err(PyValueError::new_err("decoder program and package paths must be absolute"));
    }
    let cwd = entry.parent().ok_or_else(|| PyValueError::new_err("missing decoder program directory"))?;
    let command = PyList::empty(py);
    command.append(base)?;
    for arg in ["-I", "-B", "-S", "-u"] {
        command.append(arg)?;
    }
    command.append(&entry)?;
    command.append("--confined-posix")?;
    command.append(std::process::id().to_string())?;
    for path in libraries {
        command.append(path)?;
    }
    let subprocess = py.import("subprocess")?;
    let options = PyDict::new(py);
    options.set_item("cwd", cwd)?;
    options.set_item("env", PyDict::new(py))?;
    options.set_item("start_new_session", true)?;
    options.set_item("close_fds", true)?;
    options.set_item("stdin", subprocess.getattr("PIPE")?)?;
    options.set_item("stdout", subprocess.getattr("PIPE")?)?;
    options.set_item("stderr", subprocess.getattr("DEVNULL")?)?;
    owner.call((command,), Some(&options))
}

#[cfg(unix)]
#[pyfunction]
fn limit_decoder_cpu(seconds: u32) -> io::Result<()> {
    // CPU is cumulative. Preserve tighter inherited bounds and give the parent an identifiable
    // SIGXCPU before the kernel hard stop one CPU second later.
    unsafe {
        let mut cpu: libc::rlimit = std::mem::zeroed();
        if libc::getrlimit(libc::RLIMIT_CPU, &mut cpu) == -1 {
            return Err(io::Error::last_os_error());
        }
        let seconds = libc::rlim_t::from(seconds);
        cpu.rlim_max = cpu.rlim_max.min(seconds + 1);
        cpu.rlim_cur = cpu.rlim_cur.min(seconds).min(cpu.rlim_max);
        if libc::setrlimit(libc::RLIMIT_CPU, &cpu) == -1 {
            return Err(io::Error::last_os_error());
        }
        let no_dump = libc::rlimit { rlim_cur: 0, rlim_max: 0 };
        if libc::setrlimit(libc::RLIMIT_CORE, &no_dump) == -1 {
            return Err(io::Error::last_os_error());
        }
    }
    Ok(())
}

#[cfg(unix)]
pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_function(wrap_pyfunction!(spawn_posix_decoder, module)?)?;
    module.add_function(wrap_pyfunction!(limit_decoder_cpu, module)?)
}
