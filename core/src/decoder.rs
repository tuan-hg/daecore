//! Windows decoder launch. The job belongs exclusively to the parent from creation to exit.
use std::ffi::{OsStr, OsString};
use std::io;
use std::mem::{size_of, size_of_val, zeroed};
use std::os::windows::ffi::{OsStrExt, OsStringExt};
use std::os::windows::io::{AsRawHandle, FromRawHandle, OwnedHandle};
use std::path::{Path, PathBuf};
use std::ptr::{null, null_mut};
use std::sync::OnceLock;

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use winapi::shared::ntdef::HANDLE;
use winapi::shared::sddl::ConvertSidToStringSidW;
use winapi::shared::winerror::{ERROR_INSUFFICIENT_BUFFER, WAIT_TIMEOUT};
use winapi::um::fileapi::GetFileType;
use winapi::um::handleapi::{DuplicateHandle, INVALID_HANDLE_VALUE};
use winapi::um::ioapiset::{CreateIoCompletionPort, GetQueuedCompletionStatus};
use winapi::um::jobapi::IsProcessInJob;
use winapi::um::jobapi2::{CreateJobObjectW, SetInformationJobObject, TerminateJobObject};
use winapi::um::processthreadsapi::*;
use winapi::um::securitybaseapi::FreeSid;
use winapi::um::synchapi::WaitForSingleObject;
use winapi::um::sysinfoapi::GetSystemWindowsDirectoryW;
use winapi::um::userenv::{
    CreateAppContainerProfile, DeleteAppContainerProfile, DeriveAppContainerSidFromAppContainerName,
};
use winapi::um::winbase::*;
use winapi::um::winnt::*;

// ProcThreadAttributeValue(number, FALSE, TRUE, FALSE) in the Windows SDK.
const HANDLE_LIST: usize = 0x20002;
const SECURITY_CAPS: usize = 0x20009;
const JOB_LIST: usize = 0x2000d;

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
        CreateAppContainerProfile(name.as_ptr(), name.as_ptr(), name.as_ptr(), null_mut(), 0, &mut sid)
    })?;
    drop(Sid(sid));
    Ok(())
}

#[pyfunction]
fn delete_decoder_profile(name: &str) -> PyResult<()> {
    hresult(unsafe { DeleteAppContainerProfile(wide(name.as_ref())?.as_ptr()) })?;
    Ok(())
}

fn raw(handle: &OwnedHandle) -> HANDLE {
    handle.as_raw_handle().cast()
}

fn inherit(source: usize) -> io::Result<OwnedHandle> {
    let mut handle = null_mut();
    unsafe {
        if GetFileType(source as HANDLE) != FILE_TYPE_PIPE {
            return Err(io::Error::other("decoder standard handle is not a pipe"));
        }
        let parent = GetCurrentProcess();
        checked(DuplicateHandle(
            parent, source as HANDLE, parent, &mut handle, 0, 1, DUPLICATE_SAME_ACCESS,
        ))?;
        Ok(OwnedHandle::from_raw_handle(handle.cast()))
    }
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

    // Win32 borrows each value through CreateProcessW. The caller keeps the three
    // values in place until that call finishes.
    unsafe fn set<T>(&mut self, key: usize, value: &T) -> io::Result<()> {
        checked(unsafe {
            UpdateProcThreadAttribute(
                self.0.as_mut_ptr().cast(), 0, key, std::ptr::from_ref(value).cast_mut().cast(),
                size_of_val(value), null_mut(), null_mut(),
            )
        })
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
        raw(&self.launched.get().expect("only a launched decoder is exposed").0)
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
            if let Err(error) = checked(unsafe { TerminateProcess(self.process(), 1) }) {
                if self.wait_for(0)?.is_none() {
                    return Err(error);
                }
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
        checked(unsafe { TerminateJobObject(raw(&self.job), 1) })?;
        Ok(())
    }

    /// Consume this job's notifications. A failed large allocation can leave peak usage far below the ceiling.
    fn take_memory_limit(&self) -> PyResult<bool> {
        let mut refused = false;
        loop {
            let (mut message, mut key, mut process) = (0, 0, null_mut());
            let ok = unsafe { GetQueuedCompletionStatus(raw(&self.notifications), &mut message, &mut key, &mut process, 0) };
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

#[pyfunction]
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
    let executable = wide(application.as_os_str())?;
    let mut command = wide(command.as_ref())?;
    let cwd = wide(directory.as_os_str())?;
    let mut environment = environment(&directory)?;
    // Audit in the trusted parent. An audit hook may refuse any stage, including after process creation.
    let audit = py.import("sys")?.getattr("audit")?;
    let stage = |name: &str, pid: u32| -> PyResult<()> {
        audit.call1(("daecore.decoder.spawn", name, pid))?;
        Ok(())
    };
    let sid = Sid::derive(&wide(profile.as_ref())?)?;
    stage("sid", 0)?;
    unsafe {
        let handle = CreateJobObjectW(null_mut(), null());
        if handle.is_null() {
            return Err(io::Error::last_os_error().into());
        }
        let job = OwnedHandle::from_raw_handle(handle.cast());
        let port = CreateIoCompletionPort(INVALID_HANDLE_VALUE, null_mut(), 0, 1);
        if port.is_null() {
            return Err(io::Error::last_os_error().into());
        }
        let notifications = OwnedHandle::from_raw_handle(port.cast());
        let mut association = JOBOBJECT_ASSOCIATE_COMPLETION_PORT { CompletionKey: null_mut(), CompletionPort: port };
        checked(SetInformationJobObject(handle, JobObjectAssociateCompletionPortInformation,
            std::ptr::from_mut(&mut association).cast(), size_of_val(&association) as u32))?;
        stage("job", 0)?;
        let mut limit: JOBOBJECT_EXTENDED_LIMIT_INFORMATION = zeroed();
        limit.BasicLimitInformation.LimitFlags = JOB_OBJECT_LIMIT_ACTIVE_PROCESS
            | JOB_OBJECT_LIMIT_JOB_MEMORY
            | JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
            | JOB_OBJECT_LIMIT_DIE_ON_UNHANDLED_EXCEPTION;
        limit.BasicLimitInformation.ActiveProcessLimit = 1;
        limit.JobMemoryLimit = memory_bytes;
        checked(SetInformationJobObject(
            handle, JobObjectExtendedLimitInformation, std::ptr::from_mut(&mut limit).cast(),
            size_of_val(&limit) as u32,
        ))?;
        stage("limits", 0)?;
        let input = inherit(pipes[0])?;
        stage("stdin", 0)?;
        let output = inherit(pipes[1])?;
        stage("stdout", 0)?;
        let errors = inherit(pipes[2])?;
        stage("stderr", 0)?;
        let handles = [raw(&input), raw(&output), raw(&errors)];
        let capabilities = SECURITY_CAPABILITIES {
            AppContainerSid: sid.0, Capabilities: null_mut(), CapabilityCount: 0, Reserved: 0,
        };
        let mut attrs = Attributes::new(3)?;
        stage("attributes", 0)?;
        attrs.set(HANDLE_LIST, &handles)?;
        stage("handle_list", 0)?;
        attrs.set(SECURITY_CAPS, &capabilities)?;
        stage("capabilities", 0)?;
        attrs.set(JOB_LIST, &handle)?;
        stage("job_list", 0)?;
        let mut start: STARTUPINFOEXW = zeroed();
        start.StartupInfo.cb = size_of_val(&start) as u32;
        start.StartupInfo.dwFlags = STARTF_USESTDHANDLES;
        start.StartupInfo.hStdInput = handles[0];
        start.StartupInfo.hStdOutput = handles[1];
        start.StartupInfo.hStdError = handles[2];
        start.lpAttributeList = attrs.0.as_mut_ptr().cast();
        let child = Py::new(py, DecoderProcess { job, notifications, launched: OnceLock::new() })?;
        let mut info: PROCESS_INFORMATION = zeroed();
        checked(CreateProcessW(
            executable.as_ptr(), command.as_mut_ptr(), null_mut(), null_mut(), 1,
            EXTENDED_STARTUPINFO_PRESENT | CREATE_SUSPENDED | CREATE_NO_WINDOW | CREATE_UNICODE_ENVIRONMENT,
            environment.as_mut_ptr().cast(), cwd.as_ptr(), &mut start.StartupInfo, &mut info,
        ))?;
        let thread = OwnedHandle::from_raw_handle(info.hThread.cast());
        child.get().launched.set((OwnedHandle::from_raw_handle(info.hProcess.cast()), info.dwProcessId))
            .expect("one process per owner");
        let finish = || -> PyResult<()> {
            stage("suspended", info.dwProcessId)?;
            let mut assigned = 0;
            checked(IsProcessInJob(info.hProcess, handle, &mut assigned))?;
            if assigned == 0 {
                return Err(io::Error::other("decoder was created outside its job").into());
            }
            stage("assigned", info.dwProcessId)?;
            match ResumeThread(raw(&thread)) {
                1 => (),
                u32::MAX => return Err(io::Error::last_os_error().into()),
                _ => return Err(io::Error::other("unexpected decoder suspend count").into()),
            }
            stage("resumed", info.dwProcessId)
        };
        if let Err(error) = finish() {
            let owner = child.get();
            if let Err(cleanup) = py.detach(|| owner.abort_start(stop_milliseconds)) {
                let failure = PyErr::from(cleanup);
                failure.set_cause(py, Some(error));
                failure.value(py).setattr("decoder_process", child)?;
                return Err(failure);
            }
            return Err(error);
        }
        Ok(child)
    }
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
