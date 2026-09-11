//! A read-only SQL table over compact match bits. No Python callback per row.
use libsqlite3_sys as sql;
use std::ffi::{c_char, c_int, c_void};

pub(crate) const ROWS: u64 = 65536;
const BYTES: usize = ROWS as usize / 8;

#[repr(C)]
struct Table {
    base: sql::sqlite3_vtab,
    api: *const sql::sqlite3_api_routines,
}
#[repr(C)]
struct Cursor {
    base: sql::sqlite3_vtab_cursor,
    blocks: Vec<(u64, Vec<u8>)>,
    block: usize,
    offset: usize,
    atom: Option<i64>,
}
impl Cursor {
    fn advance(&mut self) {
        self.atom = None;
        while self.block < self.blocks.len() {
            let (block, bits) = &self.blocks[self.block];
            while self.offset < ROWS as usize {
                let byte = self.offset / 8;
                let remaining = bits[byte] & (0xff << (self.offset % 8));
                if remaining != 0 {
                    let position = byte * 8 + remaining.trailing_zeros() as usize;
                    self.atom = Some((block * ROWS + position as u64) as i64);
                    self.offset = position + 1;
                    return;
                }
                self.offset = (byte + 1) * 8;
            }
            self.block += 1;
            self.offset = 0;
        }
    }
}

unsafe extern "C" fn connect(
    db: *mut sql::sqlite3,
    auxiliary: *mut c_void,
    _: c_int,
    _: *const *const c_char,
    output: *mut *mut sql::sqlite3_vtab,
    _: *mut *mut c_char,
) -> c_int {
    unsafe {
        let api = auxiliary.cast::<sql::sqlite3_api_routines>();
        let rc = (*api).declare_vtab.unwrap()(
            db,
            c"CREATE TABLE x(atom_id INTEGER, blocks HIDDEN)".as_ptr(),
        );
        if rc != sql::SQLITE_OK {
            return rc;
        }
        let table = Box::new(Table {
            base: std::mem::zeroed(),
            api,
        });
        *output = Box::into_raw(table).cast();
        sql::SQLITE_OK
    }
}
unsafe extern "C" fn disconnect(table: *mut sql::sqlite3_vtab) -> c_int {
    unsafe {
        drop(Box::from_raw(table.cast::<Table>()));
    }
    sql::SQLITE_OK
}
unsafe extern "C" fn best_index(
    _: *mut sql::sqlite3_vtab,
    info: *mut sql::sqlite3_index_info,
) -> c_int {
    unsafe {
        let info = &mut *info;
        for i in 0..info.nConstraint as usize {
            let condition = &*info.aConstraint.add(i);
            if condition.iColumn == 1
                && condition.op as c_int == sql::SQLITE_INDEX_CONSTRAINT_EQ
                && condition.usable != 0
            {
                (*info.aConstraintUsage.add(i)).argvIndex = 1;
                (*info.aConstraintUsage.add(i)).omit = 1;
                info.estimatedCost = 1000.;
                info.estimatedRows = 1000;
                if info.nOrderBy == 1 {
                    let order = &*info.aOrderBy;
                    info.orderByConsumed = (order.iColumn == 0 && order.desc == 0) as c_int;
                }
                return sql::SQLITE_OK;
            }
        }
        sql::SQLITE_CONSTRAINT
    }
}
unsafe extern "C" fn open(
    table: *mut sql::sqlite3_vtab,
    output: *mut *mut sql::sqlite3_vtab_cursor,
) -> c_int {
    let cursor = Box::new(Cursor {
        base: sql::sqlite3_vtab_cursor { pVtab: table },
        blocks: Vec::new(),
        block: 0,
        offset: 0,
        atom: None,
    });
    unsafe {
        *output = Box::into_raw(cursor).cast();
    }
    sql::SQLITE_OK
}
unsafe extern "C" fn close(cursor: *mut sql::sqlite3_vtab_cursor) -> c_int {
    unsafe {
        drop(Box::from_raw(cursor.cast::<Cursor>()));
    }
    sql::SQLITE_OK
}
unsafe extern "C" fn filter(
    cursor: *mut sql::sqlite3_vtab_cursor,
    _: c_int,
    _: *const c_char,
    argc: c_int,
    argv: *mut *mut sql::sqlite3_value,
) -> c_int {
    unsafe {
        let cursor = &mut *cursor.cast::<Cursor>();
        cursor.blocks.clear();
        cursor.block = 0;
        cursor.offset = 0;
        cursor.atom = None;
        let api = &*(*cursor.base.pVtab.cast::<Table>()).api;
        if argc != 1 || api.value_type.unwrap()(*argv) != sql::SQLITE_BLOB {
            return sql::SQLITE_MISMATCH;
        }
        let length = api.value_bytes.unwrap()(*argv) as usize;
        if length % (8 + BYTES) != 0 {
            return sql::SQLITE_MISMATCH;
        }
        if length == 0 {
            return sql::SQLITE_OK;
        }
        let data = api.value_blob.unwrap()(*argv).cast::<u8>();
        if data.is_null() {
            return sql::SQLITE_NOMEM;
        }
        let data = std::slice::from_raw_parts(data, length);
        let mut previous = None;
        for chunk in data.chunks_exact(8 + BYTES) {
            let block = u64::from_le_bytes(chunk[..8].try_into().unwrap());
            if block > i64::MAX as u64 / ROWS || previous.is_some_and(|p| p >= block) {
                return sql::SQLITE_MISMATCH;
            }
            cursor.blocks.push((block, chunk[8..].to_vec()));
            previous = Some(block);
        }
        cursor.advance();
        sql::SQLITE_OK
    }
}
unsafe extern "C" fn next(cursor: *mut sql::sqlite3_vtab_cursor) -> c_int {
    unsafe {
        (*cursor.cast::<Cursor>()).advance();
    }
    sql::SQLITE_OK
}
unsafe extern "C" fn eof(cursor: *mut sql::sqlite3_vtab_cursor) -> c_int {
    unsafe { (*cursor.cast::<Cursor>()).atom.is_none() as c_int }
}
unsafe extern "C" fn column(
    cursor: *mut sql::sqlite3_vtab_cursor,
    context: *mut sql::sqlite3_context,
    column: c_int,
) -> c_int {
    unsafe {
        let cursor = &*cursor.cast::<Cursor>();
        let api = &*(*cursor.base.pVtab.cast::<Table>()).api;
        if column == 0 {
            if let Some(atom) = cursor.atom {
                api.result_int64.unwrap()(context, atom);
            } else {
                api.result_null.unwrap()(context);
            }
        } else {
            api.result_null.unwrap()(context);
        }
        sql::SQLITE_OK
    }
}
unsafe extern "C" fn rowid(cursor: *mut sql::sqlite3_vtab_cursor, output: *mut i64) -> c_int {
    unsafe {
        match (*cursor.cast::<Cursor>()).atom {
            Some(atom) => {
                *output = atom;
                sql::SQLITE_OK
            }
            None => sql::SQLITE_ERROR,
        }
    }
}

static MODULE: sql::sqlite3_module = sql::sqlite3_module {
    iVersion: 1,
    xConnect: Some(connect),
    xBestIndex: Some(best_index),
    xDisconnect: Some(disconnect),
    xOpen: Some(open),
    xClose: Some(close),
    xFilter: Some(filter),
    xNext: Some(next),
    xEof: Some(eof),
    xColumn: Some(column),
    xRowid: Some(rowid),
    ..unsafe { std::mem::zeroed() }
};

pub unsafe fn register(db: *mut sql::sqlite3, api: *const sql::sqlite3_api_routines) -> c_int {
    unsafe {
        (*api).create_module_v2.unwrap()(
            db,
            c"daecore_matches".as_ptr(),
            &MODULE,
            api.cast_mut().cast(),
            None,
        )
    }
}
