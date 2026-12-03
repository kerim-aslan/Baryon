// Copyright (C) 2025-2026 Kerim Aslan
// SPDX-License-Identifier: GPL-3.0-only

//! Platform mouse cursor locking and centering for smooth 3D camera aiming.

#[cfg(windows)]
mod imp {
	use core::ffi::c_void;

	#[repr(C)]
	#[derive(Default, Clone, Copy)]
	struct WinPoint {
		x: i32,
		y: i32,
	}

	#[repr(C)]
	#[derive(Default, Clone, Copy)]
	struct WinRect {
		left: i32,
		top: i32,
		right: i32,
		bottom: i32,
	}

	#[link(name = "user32")]
	unsafe extern "system" {
		fn GetForegroundWindow() -> *mut c_void;
		fn GetClientRect(hwnd: *mut c_void, rect: *mut WinRect) -> i32;
		fn ClientToScreen(hwnd: *mut c_void, point: *mut WinPoint) -> i32;
		fn GetCursorPos(point: *mut WinPoint) -> i32;
		fn SetCursorPos(x: i32, y: i32) -> i32;
		fn ClipCursor(rect: *const WinRect) -> i32;
		fn ShowCursor(b_show: i32) -> i32;
	}

	pub struct MouseLocker {
		hwnd: *mut c_void,
		locked: bool,
		cursor_hidden: bool,
	}

	fn window_client_screen_rect(hwnd: *mut c_void) -> Option<(WinRect, i32, i32)> {
		if hwnd.is_null() {
			return None;
		}
		let mut client = WinRect::default();
		let ok = unsafe { GetClientRect(hwnd, &mut client) };
		if ok == 0 {
			return None;
		}
		let mut tl = WinPoint {
			x: client.left,
			y: client.top,
		};
		let mut br = WinPoint {
			x: client.right,
			y: client.bottom,
		};
		let ok_tl = unsafe { ClientToScreen(hwnd, &mut tl) };
		let ok_br = unsafe { ClientToScreen(hwnd, &mut br) };
		if ok_tl == 0 || ok_br == 0 {
			return None;
		}
		if br.x <= tl.x + 16 || br.y <= tl.y + 16 {
			return None;
		}
		let rect = WinRect {
			left: tl.x,
			top: tl.y,
			right: br.x,
			bottom: br.y,
		};
		let cx = tl.x + (br.x - tl.x) / 2;
		let cy = tl.y + (br.y - tl.y) / 2;
		Some((rect, cx, cy))
	}

	impl MouseLocker {
		#[must_use]
		pub const fn new() -> Self {
			Self {
				hwnd: core::ptr::null_mut(),
				locked: false,
				cursor_hidden: false,
			}
		}

		pub fn lock(&mut self) -> bool {
			let hwnd = unsafe { GetForegroundWindow() };
			let Some((rect, cx, cy)) = window_client_screen_rect(hwnd) else {
				return false;
			};
			unsafe {
				ClipCursor(&rect);
				SetCursorPos(cx, cy);
				if !self.cursor_hidden {
					ShowCursor(0);
					self.cursor_hidden = true;
				}
			}
			self.hwnd = hwnd;
			self.locked = true;
			true
		}

		pub fn unlock(&mut self) {
			unsafe {
				ClipCursor(core::ptr::null());
				if self.cursor_hidden {
					ShowCursor(1);
					self.cursor_hidden = false;
				}
			}
			self.locked = false;
			self.hwnd = core::ptr::null_mut();
		}

		pub fn poll_delta(&mut self) -> Option<(f32, f32)> {
			if !self.locked {
				return None;
			}
			let fg = unsafe { GetForegroundWindow() };
			if fg != self.hwnd {
				self.unlock();
				return None;
			}
			let Some((rect, cx, cy)) = window_client_screen_rect(self.hwnd) else {
				self.unlock();
				return None;
			};
			unsafe {
				ClipCursor(&rect);
			}
			let mut pt = WinPoint::default();
			if unsafe { GetCursorPos(&mut pt) } == 0 {
				return None;
			}
			let dx = pt.x - cx;
			let dy = pt.y - cy;
			if dx != 0 || dy != 0 {
				unsafe {
					SetCursorPos(cx, cy);
				}
				return Some((dx as f32, dy as f32));
			}
			None
		}

		#[must_use]
		pub const fn is_locked(&self) -> bool {
			self.locked
		}
	}

	impl Drop for MouseLocker {
		fn drop(&mut self) {
			self.unlock();
		}
	}
}

#[cfg(not(windows))]
mod imp {
	pub struct MouseLocker;

	impl MouseLocker {
		#[must_use]
		pub const fn new() -> Self {
			Self
		}

		pub fn lock(&mut self) -> bool {
			false
		}

		pub fn unlock(&mut self) {}

		pub fn poll_delta(&mut self) -> Option<(f32, f32)> {
			None
		}

		#[must_use]
		pub const fn is_locked(&self) -> bool {
			false
		}
	}
}

pub use imp::MouseLocker;
