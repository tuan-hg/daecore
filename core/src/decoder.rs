//! Windows decoder launch. The job belongs exclusively to the parent from creation to exit.
use std::ffi::{OsStr, OsString, c_void};
use std::io;
use std::mem::size_of_val;
use std::os::windows::ffi::{OsStrExt, OsStringExt};
use std::os::windows::io::{AsRawHandle, FromRawHandle, OwnedHandle};
use std::path::{Path, PathBuf};
use std::ptr::{null, null_mut};
use std::sync::OnceLock;

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use windows_sys::Win32::Foundation::{
    DUPLICATE_SAME_ACCESS, DuplicateHandle, ERROR_INSUFFICIENT_BUFFER, HANDLE, INVALID_HANDLE_VALUE, LocalFree,
    WAIT_OBJECT_0, WAIT_TIMEOUT,
};
use windows_sys::Win32::Globalization::lstrlenW;
use windows_sys::Win32::Security::Authorization::ConvertSidToStringSidW;
use windows_sys::Win32::Security::Isolation::{
    CreateAppContainerProfile, DeleteAppContainerProfile, DeriveAppContainerSidFromAppContainerName,
};
use windows_sys::Win32::Security::{FreeSid, PSID, SECURITY_CAPABILITIES};
use windows_sys::Win32::Storage::FileSystem::{FILE_TYPE_PIPE, GetFileType};
use windows_sys::Win32::System::IO::{CreateIoCompletionPort, GetQueuedCompletionStatus};
use windows_sys::Win32::System::JobObjects::*;
use windows_sys::Win32::System::SystemInformation::GetSystemWindowsDirectoryW;
use windows_sys::Win32::System::SystemServices::JOB_OBJECT_MSG_JOB_MEMORY_LIMIT;
use windows_sys::Win32::System::Threading::*;

fn wide(value: &OsStr) -> PyResult<Vec<u16>> {
    let mut units: Vec<_> = value.encode_wide().collect();
    if units.contains(&0) {
        return Err(PyValueError::new_err("embedded NUL in decoder launch argument"));
    }
    units.push(0);
    Ok(units)
}

fn checked(ok: i32) -> io::Result<()> {
    if ok == 0 {
        Err(io::Error::last_os_error())
    } else {
        Ok(())
    }
}

fn hresult(hr: i32) -> io::Result<()> {
    if hr >= 0 {
        return Ok(());
    }
    let code = if hr as u32 >> 16 == 0x8007 { hr & 0xffff } else { hr };
    Err(io::Error::from_raw_os_error(code))
}

struct Sid(PSID);
impl Drop for Sid {
    fn drop(&mut self) {
        unsafe { FreeSid(self.0); }
    }
}

impl Sid {
    fn derive(name: &[u16]) -> io::Result<Self> {
        let mut sid = null_mut();
        hresult(unsafe { DeriveAppContainerSidFromAppContainerName(name.as_ptr(), &mut sid) })?;
        Ok(Self(sid))
    }

    fn text(&self) -> io::Result<String> {
        let mut text = null_mut();
        checked(unsafe { ConvertSidToStringSidW(self.0, &mut text) })?;
        // The API guarantees a NUL-terminated ASCII SID.
        unsafe {
            let length = lstrlenW(text) as usize;
            let value = String::from_utf16_lossy(std::slice::from_raw_parts(text, length));
            LocalFree(text.cast());
            Ok(value)
        }
    }
}

#[pyfunction]
fn decoder_profile_sid(name: &str) -> PyResult<String> {
    Ok(Sid::derive(&wide(name.as_ref())?)?.text()?)
}

#[pyfunction]
fn create_decoder_profile(name: &str) -> PyResult<()> {
    let name = wide(name.as_ref())?;
    let mut sid = null_mut();
    hresult(unsafe {
        CreateAppContainerProfile(name.as_ptr(), name.as_ptr(), name.as_ptr(), null(), 0, &mut sid)
    })?;
    drop(Sid(sid));
    Ok(())
}

#[pyfunction]
fn delete_decoder_profile(name: &str) -> PyResult<()> {
    hresult(unsafe { DeleteAppContainerProfile(wide(name.as_ref())?.as_ptr()) })?;
    Ok(())
}

/// Own a handle that a call returns, or read why it returned none.
fn owned(handle: HANDLE) -> io::Result<OwnedHandle> {
    if handle.is_null() {
        return Err(io::Error::last_os_error());
    }
    // SAFETY: the caller just received this handle and passes it on nowhere else.
    Ok(unsafe { OwnedHandle::from_raw_handle(handle) })
}

fn information<T: Default>(value: impl FnOnce(&mut T)) -> T {
    let mut information = T::default();
    value(&mut information);
    information
}

fn inherit(source: usize) -> io::Result<OwnedHandle> {
    let mut handle = null_mut();
    unsafe {
        if GetFileType(source as HANDLE) != FILE_TYPE_PIPE {
            return Err(io::Error::other("decoder standard handle is not a pipe"));
        }
        let parent = GetCurrentProcess();
        checked(DuplicateHandle(parent, source as HANDLE, parent, &mut handle, 0, 1, DUPLICATE_SAME_ACCESS))?;
    }
    owned(handle)
}

struct Attributes(Vec<usize>);

impl Attributes {
    fn new(count: u32) -> io::Result<Self> {
        let mut size = 0;
        unsafe { InitializeProcThreadAttributeList(null_mut(), count, 0, &mut size); }
        let error = io::Error::last_os_error();
        if error.raw_os_error() != Some(ERROR_INSUFFICIENT_BUFFER as i32) || size == 0 {
            return Err(error);
        }
        let mut storage = vec![0usize; size.div_ceil(size_of::<usize>())];
        checked(unsafe {
            InitializeProcThreadAttributeList(storage.as_mut_ptr().cast(), count, 0, &mut size)
        })?;
        Ok(Self(storage))
    }

    // Win32 borrows each value through CreateProcessW. The caller keeps the
    // values in place until that call finishes.
    unsafe fn set<T>(&mut self, key: u32, value: &T) -> io::Result<()> {
        let (list, value, size) = (self.0.as_mut_ptr().cast(), std::ptr::from_ref(value).cast(), size_of_val(value));
        checked(unsafe { UpdateProcThreadAttribute(list, 0, key as usize, value, size, null_mut(), null()) })
    }
}
impl Drop for Attributes {
    fn drop(&mut self) {
        unsafe { DeleteProcThreadAttributeList(self.0.as_mut_ptr().cast()); }
    }
}

#[pyclass(frozen, module = "daecore_core._native")]
struct DecoderProcess {
    job: OwnedHandle,
    notifications: OwnedHandle,
    // Allocate the Python owner before CreateProcessW. No fallible allocation
    // then stands between a successful create and custody of the process handle.
    launched: OnceLock<(OwnedHandle, u32)>,
}

impl DecoderProcess {
    fn process(&self) -> HANDLE {
        self.launched.get().expect("only a launched decoder is exposed").0.as_raw_handle()
    }

    fn wait_for(&self, milliseconds: u32) -> io::Result<Option<u32>> {
        match unsafe { WaitForSingleObject(self.process(), milliseconds) } {
            WAIT_OBJECT_0 => {
                let mut status = 0;
                checked(unsafe { GetExitCodeProcess(self.process(), &mut status) })?;
                Ok(Some(status))
            }
            WAIT_TIMEOUT => Ok(None),
            _ => Err(io::Error::last_os_error()),
        }
    }

    fn abort_start(&self, milliseconds: u32) -> io::Result<()> {
        // Even a failure to verify job membership must stop this particular process.
        if self.wait_for(0)?.is_none() {
            if let Err(error) = checked(unsafe { TerminateProcess(self.process(), 1) })
                && self.wait_for(0)?.is_none()
            {
                return Err(error);
            }
            if self.wait_for(milliseconds)?.is_none() {
                return Err(io::Error::new(io::ErrorKind::TimedOut, "decoder did not stop after launch failed"));
            }
        }
        Ok(())
    }
}

#[pymethods]
impl DecoderProcess {
    #[getter]
    fn pid(&self) -> u32 {
        self.launched.get().expect("only a launched decoder is exposed").1
    }

    fn wait(&self, py: Python<'_>, milliseconds: u32) -> PyResult<Option<u32>> {
        if milliseconds == INFINITE {
            return Err(PyValueError::new_err("decoder wait needs a finite timeout"));
        }
        Ok(py.detach(|| self.wait_for(milliseconds))?)
    }

    fn terminate(&self) -> PyResult<()> {
        checked(unsafe { TerminateJobObject(self.job.as_raw_handle(), 1) })?;
        Ok(())
    }

    /// Consume this job's notifications. A failed large allocation can leave peak usage far below the ceiling.
    fn take_memory_limit(&self) -> PyResult<bool> {
        let mut refused = false;
        loop {
            let (mut message, mut key, mut process) = (0, 0, null_mut());
            let ok = unsafe { GetQueuedCompletionStatus(self.notifications.as_raw_handle(), &mut message, &mut key, &mut process, 0) };
            if ok == 0 {
                let error = io::Error::last_os_error();
                if error.raw_os_error() == Some(WAIT_TIMEOUT as i32) {
                    return Ok(refused);
                }
                return Err(error.into());
            }
            refused |= message == JOB_OBJECT_MSG_JOB_MEMORY_LIMIT;
        }
    }
}

fn environment(directory: &Path) -> PyResult<Vec<u16>> {
    let size = unsafe { GetSystemWindowsDirectoryW(null_mut(), 0) };
    if size == 0 {
        return Err(io::Error::last_os_error().into());
    }
    let mut buffer = vec![0; size as usize];
    let size = unsafe { GetSystemWindowsDirectoryW(buffer.as_mut_ptr(), size) } as usize;
    if size == 0 || size >= buffer.len() {
        return Err(io::Error::other("could not resolve the Windows system root").into());
    }
    let system = PathBuf::from(OsString::from_wide(&buffer[..size]));
    let system32 = system.join("System32");
    let mut block = Vec::new();
    for (key, value) in [
        ("LOCALAPPDATA=", directory), ("PATH=", system32.as_path()), ("SystemRoot=", system.as_path()),
    ] {
        block.extend(key.encode_utf16());
        block.extend(wide(value.as_os_str())?);
    }
    block.push(0);
    Ok(block)
}

/// Report each step to Python's audit hooks in the trusted parent. A hook may
/// refuse any step, including one after process creation.
struct Audit<'py>(Bound<'py, PyAny>);

impl Audit<'_> {
    fn stage(&self, name: &str, pid: u32) -> PyResult<()> {
        self.0.call1(("daecore.decoder.spawn", name, pid))?;
        Ok(())
    }
}

/// Apply one setting to a job.
fn set_job<T>(job: &OwnedHandle, class: JOBOBJECTINFOCLASS, value: &T) -> io::Result<()> {
    let (value, size) = (std::ptr::from_ref(value).cast(), size_of_val(value) as u32);
    checked(unsafe { SetInformationJobObject(job.as_raw_handle(), class, value, size) })
}

/// The job that bounds the decoder and ends it with the parent, and the port that reports its refused memory.
fn create_job(audit: &Audit, memory_bytes: usize) -> PyResult<(OwnedHandle, OwnedHandle)> {
    let job = owned(unsafe { CreateJobObjectW(null(), null()) })?;
    let port = owned(unsafe { CreateIoCompletionPort(INVALID_HANDLE_VALUE, null_mut(), 0, 1) })?;
    let association =
        JOBOBJECT_ASSOCIATE_COMPLETION_PORT { CompletionKey: null_mut(), CompletionPort: port.as_raw_handle() };
    set_job(&job, JobObjectAssociateCompletionPortInformation, &association)?;
    audit.stage("job", 0)?;
    let limits = information(|limits: &mut JOBOBJECT_EXTENDED_LIMIT_INFORMATION| {
        limits.BasicLimitInformation.LimitFlags = JOB_OBJECT_LIMIT_ACTIVE_PROCESS
            | JOB_OBJECT_LIMIT_JOB_MEMORY
            | JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
            | JOB_OBJECT_LIMIT_DIE_ON_UNHANDLED_EXCEPTION;
        limits.BasicLimitInformation.ActiveProcessLimit = 1;
        limits.JobMemoryLimit = memory_bytes;
    });
    set_job(&job, JobObjectExtendedLimitInformation, &limits)?;
    audit.stage("limits", 0)?;
    Ok((job, port))
}

/// The three pipe ends the decoder inherits, and nothing else.
fn inherit_pipes(audit: &Audit, pipes: [usize; 3]) -> PyResult<[OwnedHandle; 3]> {
    let input = inherit(pipes[0])?;
    audit.stage("stdin", 0)?;
    let output = inherit(pipes[1])?;
    audit.stage("stdout", 0)?;
    let errors = inherit(pipes[2])?;
    audit.stage("stderr", 0)?;
    Ok([input, output, errors])
}

/// Protections that hold for the whole life of the decoder. It loads its
/// libraries only from its own folders and from System32, so it never needs what
/// they refuse. The values are Microsoft's, from WinBase.h. Python does not start
/// without the window system (bit 28) or without new code at run time (bit 36).
const PROTECTIONS: u64 = 1 << 24 // A wrong handle ends the process.
    | 1 << 32 // No extensions that other programs add to every process.
    | 1 << 48 // No fonts except the installed ones.
    | 1 << 52 // No libraries from another computer.
    | 1 << 56 // No libraries that an untrusted process could write.
    | 1 << 60; // System32 before the program's own folder.

/// What to start, in the form Windows takes it.
struct Launch {
    executable: Vec<u16>,
    command: Vec<u16>,
    directory: Vec<u16>,
    environment: Vec<u16>,
    sid: Sid,
}

impl Launch {
    /// Start the program suspended, inside its job and its container.
    fn create(&mut self, audit: &Audit, job: &OwnedHandle, pipes: &[OwnedHandle; 3]) -> PyResult<PROCESS_INFORMATION> {
        let job = job.as_raw_handle();
        let handles = [pipes[0].as_raw_handle(), pipes[1].as_raw_handle(), pipes[2].as_raw_handle()];
        let capabilities = SECURITY_CAPABILITIES {
            AppContainerSid: self.sid.0, Capabilities: null_mut(), CapabilityCount: 0, Reserved: 0,
        };
        let mut attributes = Attributes::new(4)?;
        audit.stage("attributes", 0)?;
        unsafe { attributes.set(PROC_THREAD_ATTRIBUTE_HANDLE_LIST, &handles) }?;
        audit.stage("handle_list", 0)?;
        unsafe { attributes.set(PROC_THREAD_ATTRIBUTE_SECURITY_CAPABILITIES, &capabilities) }?;
        audit.stage("capabilities", 0)?;
        unsafe { attributes.set(PROC_THREAD_ATTRIBUTE_JOB_LIST, &job) }?;
        audit.stage("job_list", 0)?;
        unsafe { attributes.set(PROC_THREAD_ATTRIBUTE_MITIGATION_POLICY, &PROTECTIONS) }?;
        audit.stage("protections", 0)?;
        let mut start = information(|start: &mut STARTUPINFOEXW| {
            start.StartupInfo.cb = size_of::<STARTUPINFOEXW>() as u32;
            start.StartupInfo.dwFlags = STARTF_USESTDHANDLES;
            [start.StartupInfo.hStdInput, start.StartupInfo.hStdOutput, start.StartupInfo.hStdError] = handles;
        });
        start.lpAttributeList = attributes.0.as_mut_ptr().cast();
        let mut process = PROCESS_INFORMATION::default();
        checked(unsafe {
            CreateProcessW(
                self.executable.as_ptr(), self.command.as_mut_ptr(), null(), null(), 1,
                EXTENDED_STARTUPINFO_PRESENT | CREATE_SUSPENDED | CREATE_NO_WINDOW | CREATE_UNICODE_ENVIRONMENT,
                self.environment.as_ptr().cast::<c_void>(), self.directory.as_ptr(), &start.StartupInfo, &mut process,
            )
        })?;
        Ok(process)
    }
}

impl DecoderProcess {
    /// Let the suspended decoder run once it is proven to be in its job.
    fn resume(&self, audit: &Audit, thread: &OwnedHandle) -> PyResult<()> {
        let pid = self.pid();
        audit.stage("suspended", pid)?;
        let mut assigned = 0;
        checked(unsafe { IsProcessInJob(self.process(), self.job.as_raw_handle(), &mut assigned) })?;
        if assigned == 0 {
            return Err(io::Error::other("decoder was created outside its job").into());
        }
        audit.stage("assigned", pid)?;
        match unsafe { ResumeThread(thread.as_raw_handle()) } {
            1 => audit.stage("resumed", pid),
            u32::MAX => Err(io::Error::last_os_error().into()),
            _ => Err(io::Error::other("unexpected decoder suspend count").into()),
        }
    }
}

#[pyfunction]
#[allow(clippy::too_many_arguments)] // Python's one call, by position.
fn spawn_decoder(
    py: Python<'_>, application: PathBuf, command: &str, directory: PathBuf,
    profile: &str, pipes: [usize; 3], memory_bytes: usize, stop_milliseconds: u32,
) -> PyResult<Py<DecoderProcess>> {
    if stop_milliseconds == INFINITE {
        return Err(PyValueError::new_err("decoder stop needs a finite timeout"));
    }
    if !application.is_absolute() || !directory.is_absolute() || memory_bytes == 0 {
        return Err(PyValueError::new_err("decoder requires absolute launch paths and a positive memory bound"));
    }
    let mut launch = Launch {
        executable: wide(application.as_os_str())?,
        command: wide(command.as_ref())?,
        directory: wide(directory.as_os_str())?,
        environment: environment(&directory)?,
        sid: Sid::derive(&wide(profile.as_ref())?)?,
    };
    let audit = Audit(py.import("sys")?.getattr("audit")?);
    audit.stage("sid", 0)?;
    let (job, notifications) = create_job(&audit, memory_bytes)?;
    let pipes = inherit_pipes(&audit, pipes)?;
    let child = Py::new(py, DecoderProcess { job, notifications, launched: OnceLock::new() })?;
    let owner = child.get();
    let process = launch.create(&audit, &owner.job, &pipes)?;
    let thread = owned(process.hThread)?;
    owner.launched.set((owned(process.hProcess)?, process.dwProcessId)).expect("one process per owner");
    let Err(error) = owner.resume(&audit, &thread) else { return Ok(child) };
    if let Err(cleanup) = py.detach(|| owner.abort_start(stop_milliseconds)) {
        let failure = PyErr::from(cleanup);
        failure.set_cause(py, Some(error));
        failure.value(py).setattr("decoder_process", child)?;
        return Err(failure);
    }
    Err(error)
}

pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<DecoderProcess>()?;
    module.add_function(wrap_pyfunction!(spawn_decoder, module)?)?;
    module.add_function(wrap_pyfunction!(decoder_profile_sid, module)?)?;
    module.add_function(wrap_pyfunction!(create_decoder_profile, module)?)?;
    module.add_function(wrap_pyfunction!(delete_decoder_profile, module)?)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn environment_contains_only_system_paths_and_the_program_placeholder() {
        let directory = Path::new(r"C:\scratch program");
        let block = environment(directory).unwrap();
        let fields: Vec<_> = block.split(|unit| *unit == 0).map(String::from_utf16_lossy).collect();
        assert_eq!(fields.len(), 5);
        assert_eq!(fields[0], r"LOCALAPPDATA=C:\scratch program");
        let root = fields[2].strip_prefix("SystemRoot=").unwrap();
        assert!(Path::new(root).is_absolute());
        assert_eq!(fields[1], format!(r"PATH={root}\System32"));
        assert_eq!(&fields[3..], ["", ""]);
    }
}
