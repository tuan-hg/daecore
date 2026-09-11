//! Reuse the connection's unicode61 tokenizer without copying its Unicode tables.
//!
//! SQLite supplies an API table when loading this module. The temporary handoff
//! is thread-local and consumed by open_tokenizer on that same thread. No global
//! SQLite API is installed: stdlib SQLite and SQLCipher can coexist safely.
use std::cell::RefCell;
use std::ffi::{c_char, c_int, c_void};
use std::ptr;
use std::sync::Mutex;

use libsqlite3_sys as sql;
use pyo3::exceptions::PyRuntimeError;
use pyo3::prelude::*;
use pyo3::{PyTraverseError, PyVisit};

type Tokens = Vec<(String, usize, usize)>;

struct Context {
    tokenizer: *mut sql::Fts5Tokenizer,
    methods: sql::fts5_tokenizer,
}

// Each instance owns its tokenizer and every call is serialized by its mutex.
// The originating connection keeps the SQLite implementation loaded.
unsafe impl Send for Context {}

impl Drop for Context {
    fn drop(&mut self) {
        unsafe { (self.methods.xDelete.expect("unicode61 destructor"))(self.tokenizer) }
    }
}

thread_local! { static OPENED: RefCell<Option<Context>> = const { RefCell::new(None) }; }

#[unsafe(no_mangle)]
pub unsafe extern "C" fn sqlite3_daecore_init(
    db: *mut sql::sqlite3,
    _error: *mut *mut c_char,
    api: *const sql::sqlite3_api_routines,
) -> c_int {
    // The provider owns these pointers for the lifetime of its open connection.
    unsafe {
        if api.is_null() || db.is_null() {
            return sql::SQLITE_ERROR;
        }
        let rc = crate::membership::register(db, api);
        if rc != sql::SQLITE_OK {
            return rc;
        }
        let api = &*api;
        let mut statement = ptr::null_mut();
        let rc = api.prepare_v2.unwrap()(
            db,
            c"SELECT fts5(?1)".as_ptr(),
            -1,
            &mut statement,
            ptr::null_mut(),
        );
        if rc != sql::SQLITE_OK {
            return rc;
        }
        let mut fts: *mut sql::fts5_api = ptr::null_mut();
        let rc = api.bind_pointer.unwrap()(
            statement,
            1,
            (&mut fts as *mut *mut sql::fts5_api).cast(),
            c"fts5_api_ptr".as_ptr(),
            None,
        );
        let rc = if rc == sql::SQLITE_OK {
            api.step.unwrap()(statement)
        } else {
            rc
        };
        api.finalize.unwrap()(statement);
        if rc != sql::SQLITE_ROW || fts.is_null() {
            return sql::SQLITE_ERROR;
        }
        let mut user = ptr::null_mut();
        let mut methods: sql::fts5_tokenizer = std::mem::zeroed();
        let rc =
            (*fts).xFindTokenizer.unwrap()(fts, c"unicode61".as_ptr(), &mut user, &mut methods);
        if rc != sql::SQLITE_OK {
            return rc;
        }
        if methods.xCreate.is_none() || methods.xTokenize.is_none() || methods.xDelete.is_none() {
            return sql::SQLITE_ERROR;
        }
        let mut tokenizer = ptr::null_mut();
        let rc = methods.xCreate.unwrap()(user, ptr::null_mut(), 0, &mut tokenizer);
        if rc != sql::SQLITE_OK {
            return rc;
        }
        OPENED.with(|opened| *opened.borrow_mut() = Some(Context { tokenizer, methods }));
        sql::SQLITE_OK
    }
}

unsafe extern "C" fn collect(
    target: *mut c_void,
    _flags: c_int,
    word: *const c_char,
    length: c_int,
    start: c_int,
    end: c_int,
) -> c_int {
    unsafe {
        if word.is_null() || length < 0 || start < 0 || end < start {
            return sql::SQLITE_ERROR;
        }
        let word = std::slice::from_raw_parts(word.cast::<u8>(), length as usize);
        let Ok(word) = std::str::from_utf8(word) else {
            return sql::SQLITE_ERROR;
        };
        (&mut *target.cast::<Tokens>()).push((word.to_owned(), start as usize, end as usize));
        sql::SQLITE_OK
    }
}

#[pyclass]
pub struct Tokenizer {
    context: Mutex<Option<Context>>,
    connection: Option<Py<PyAny>>,
}

#[pymethods]
impl Tokenizer {
    fn __traverse__(&self, visit: PyVisit<'_>) -> Result<(), PyTraverseError> {
        visit.call(&self.connection)
    }

    fn __clear__(&mut self) {
        if let Ok(mut context) = self.context.lock() {
            context.take();
        }
        self.connection = None;
    }

    fn tokens(&self, py: Python<'_>, text: String) -> PyResult<Tokens> {
        py.detach(|| {
            let guard = self
                .context
                .lock()
                .map_err(|_| PyRuntimeError::new_err("tokenizer lock poisoned"))?;
            let context = guard
                .as_ref()
                .ok_or_else(|| PyRuntimeError::new_err("tokenizer is closed"))?;
            let mut tokens = Tokens::new();
            let length = c_int::try_from(text.len())
                .map_err(|_| PyRuntimeError::new_err("text exceeds tokenizer limit"))?;
            let result = unsafe {
                context.methods.xTokenize.unwrap()(
                    context.tokenizer,
                    (&mut tokens as *mut Tokens).cast(),
                    sql::FTS5_TOKENIZE_DOCUMENT as c_int,
                    text.as_ptr().cast(),
                    length,
                    Some(collect),
                )
            };
            if result != sql::SQLITE_OK {
                return Err(PyRuntimeError::new_err("unicode61 tokenization failed"));
            }
            Ok(tokens)
        })
    }
}

#[pyfunction]
pub fn open_tokenizer(py: Python<'_>, connection: Py<PyAny>, library: &str) -> PyResult<Tokenizer> {
    OPENED.with(|opened| opened.borrow_mut().take());
    let conn = connection.bind(py);
    conn.call_method1("enable_load_extension", (true,))?;
    let loaded = conn.call_method1(
        "execute",
        (
            "SELECT load_extension(?, 'sqlite3_daecore_init')",
            (library,),
        ),
    );
    let disabled = conn.call_method1("enable_load_extension", (false,));
    let context = OPENED.with(|opened| opened.borrow_mut().take());
    loaded?;
    disabled?;
    let context =
        context.ok_or_else(|| PyRuntimeError::new_err("unicode61 tokenizer was not supplied"))?;
    Ok(Tokenizer {
        context: Mutex::new(Some(context)),
        connection: Some(connection),
    })
}
