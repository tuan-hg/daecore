//! Irreversible, process-wide restrictions applied by the decoder before its first request.
use std::io;
use std::mem::offset_of;

use libc::{seccomp_data, sock_filter, sock_fprog};
use pyo3::prelude::*;

#[pyfunction]
fn prepare_linux_decoder(parent_pid: libc::pid_t) -> io::Result<()> {
    // A parent that has already died cannot deliver a future death signal.
    // Arm first, then check the launcher's identity before importing any reader.
    unsafe {
        if libc::prctl(libc::PR_SET_PDEATHSIG, libc::SIGKILL as libc::c_ulong, 0usize, 0usize, 0usize) == -1 {
            return Err(io::Error::last_os_error());
        }
        if libc::getppid() != parent_pid {
            return Err(io::Error::other("decoder parent changed during startup"));
        }
        if libc::prctl(libc::PR_SET_NO_NEW_PRIVS, 1usize, 0usize, 0usize, 0usize) == -1 {
            return Err(io::Error::last_os_error());
        }
    }
    Ok(())
}

fn instruction(code: u32, jt: u8, jf: u8, k: u32) -> sock_filter {
    sock_filter { code: code as u16, jt, jf, k }
}

fn policy() -> io::Result<Vec<sock_filter>> {
    // Linux UAPI audit.h: the machine number, 64-bit ABI and little-endian flags.
    let arch = match std::env::consts::ARCH {
        "x86_64" if cfg!(target_pointer_width = "64") => 0xc000003e,
        "aarch64" if cfg!(all(target_pointer_width = "64", target_endian = "little")) => 0xc00000b7,
        _ => return Err(io::Error::other("no decoder syscall policy for this architecture")),
    };
    let load = libc::BPF_LD | libc::BPF_W | libc::BPF_ABS;
    let equal = libc::BPF_JMP | libc::BPF_JEQ | libc::BPF_K;
    let kill = || instruction(libc::BPF_RET | libc::BPF_K, 0, 0, libc::SECCOMP_RET_KILL_PROCESS);
    let allow = || instruction(libc::BPF_RET | libc::BPF_K, 0, 0, libc::SECCOMP_RET_ALLOW);
    let mut filter = vec![
        instruction(load, 0, 0, offset_of!(seccomp_data, arch) as u32),
        instruction(equal, 1, 0, arch),
        kill(),
        instruction(load, 0, 0, offset_of!(seccomp_data, nr) as u32),
    ];
    // Only the three standard streams survive warm-up. No call here acquires a descriptor.
    for number in [
        libc::SYS_read, libc::SYS_write, libc::SYS_close, libc::SYS_fstat,
        libc::SYS_brk, libc::SYS_mmap, libc::SYS_mprotect, libc::SYS_mremap,
        libc::SYS_munmap, libc::SYS_madvise, libc::SYS_futex, libc::SYS_sched_yield,
        libc::SYS_clock_gettime, libc::SYS_gettimeofday, libc::SYS_getrusage,
        libc::SYS_getpid, libc::SYS_gettid, libc::SYS_getrandom,
        libc::SYS_rt_sigreturn, libc::SYS_rt_sigaction, libc::SYS_rt_sigprocmask,
        libc::SYS_sigaltstack, libc::SYS_restart_syscall, libc::SYS_exit, libc::SYS_exit_group,
    ] {
        filter.push(instruction(equal, 0, 1, number as u32));
        filter.push(allow());
    }
    // SIGSYS is observable by the parent even if a parser would ignore EPERM.
    filter.push(kill());
    Ok(filter)
}

#[pyfunction]
fn seal_linux_decoder() -> io::Result<()> {
    let mut filter = policy()?;
    let program = sock_fprog { len: filter.len() as u16, filter: filter.as_mut_ptr() };
    let mut action = libc::SECCOMP_RET_KILL_PROCESS;
    if unsafe { libc::syscall(libc::SYS_seccomp, libc::SECCOMP_GET_ACTION_AVAIL, 0u32, &mut action) } == -1 {
        return Err(io::Error::last_os_error());
    }
    let result = unsafe {
        libc::syscall(libc::SYS_seccomp, libc::SECCOMP_SET_MODE_FILTER,
                      libc::SECCOMP_FILTER_FLAG_TSYNC, &program)
    };
    match result {
        0 => Ok(()),
        -1 => Err(io::Error::last_os_error()),
        tid => Err(io::Error::other(format!("could not synchronize decoder filter on thread {tid}"))),
    }
}

pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_function(wrap_pyfunction!(prepare_linux_decoder, module)?)?;
    module.add_function(wrap_pyfunction!(seal_linux_decoder, module)?)
}

#[cfg(test)]
mod tests {
    use super::*;

    // Run the actual classic BPF instructions with synthetic seccomp_data. An ordinary
    // native process cannot exercise the wrong audit architecture in a live kernel test.
    fn decision(arch: u32, nr: u32) -> u32 {
        let program = policy().unwrap();
        let mut accumulator = 0;
        let mut pc = 0;
        loop {
            let op = &program[pc];
            pc += 1;
            match op.code as u32 {
                code if code == (libc::BPF_LD | libc::BPF_W | libc::BPF_ABS) => {
                    accumulator = if op.k == offset_of!(seccomp_data, arch) as u32 {
                        arch
                    } else {
                        assert_eq!(op.k, offset_of!(seccomp_data, nr) as u32);
                        nr
                    };
                }
                code if code == (libc::BPF_JMP | libc::BPF_JEQ | libc::BPF_K) => {
                    pc += usize::from(if accumulator == op.k { op.jt } else { op.jf });
                }
                code if code == (libc::BPF_RET | libc::BPF_K) => return op.k,
                _ => panic!("unexpected decoder filter instruction"),
            }
        }
    }

    #[test]
    fn filter_checks_abi_before_accepting_a_syscall_number() {
        let arch = if cfg!(target_arch = "x86_64") { 0xc000003e } else { 0xc00000b7 };
        assert_eq!(decision(arch, libc::SYS_read as u32), libc::SECCOMP_RET_ALLOW);
        assert_eq!(decision(0, libc::SYS_read as u32), libc::SECCOMP_RET_KILL_PROCESS);
        for nr in [libc::SYS_read as u32 | 0x40000000, libc::SYS_openat as u32,
                   libc::SYS_socket as u32, libc::SYS_clone as u32, u32::MAX] {
            assert_eq!(decision(arch, nr), libc::SECCOMP_RET_KILL_PROCESS);
        }
    }
}
