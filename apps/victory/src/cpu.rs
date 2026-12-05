//! The processor check: the title's code is built for Zen 2 and needs AVX2, so the
//! processor must have the x86-64-v3 feature set, and Windows must save the AVX state.

/// The raw `cpuid` and `xgetbv` answers the check reads.
#[derive(Clone, Copy, Default)]
struct Regs {
    /// Leaf 1, ECX.
    leaf1_ecx: u32,
    /// Leaf 7 sub-leaf 0, EBX (zero when the processor has no leaf 7).
    leaf7_ebx: u32,
    /// Leaf `0x8000_0001`, ECX (zero when the processor has no such leaf).
    ext1_ecx: u32,
    /// XCR0 (zero when the OS does not use XSAVE).
    xcr0: u64,
}

/// A `cpuid` register in [`Regs`].
#[derive(Clone, Copy)]
enum Reg {
    Leaf1Ecx,
    Leaf7Ebx,
    Ext1Ecx,
}

impl Reg {
    fn of(self, regs: &Regs) -> u32 {
        match self {
            Self::Leaf1Ecx => regs.leaf1_ecx,
            Self::Leaf7Ebx => regs.leaf7_ebx,
            Self::Ext1Ecx => regs.ext1_ecx,
        }
    }
}

/// The x86-64-v3 features (with those of v2) and where `cpuid` reports them.
const FEATURES: [(&str, Reg, u32); 15] = [
    ("SSE3", Reg::Leaf1Ecx, 0),
    ("SSSE3", Reg::Leaf1Ecx, 9),
    ("FMA", Reg::Leaf1Ecx, 12),
    ("CMPXCHG16B", Reg::Leaf1Ecx, 13),
    ("SSE4.1", Reg::Leaf1Ecx, 19),
    ("SSE4.2", Reg::Leaf1Ecx, 20),
    ("MOVBE", Reg::Leaf1Ecx, 22),
    ("POPCNT", Reg::Leaf1Ecx, 23),
    ("AVX", Reg::Leaf1Ecx, 28),
    ("F16C", Reg::Leaf1Ecx, 29),
    ("BMI1", Reg::Leaf7Ebx, 3),
    ("AVX2", Reg::Leaf7Ebx, 5),
    ("BMI2", Reg::Leaf7Ebx, 8),
    ("LAHF/SAHF", Reg::Ext1Ecx, 0),
    ("LZCNT", Reg::Ext1Ecx, 5),
];

/// Leaf 1 ECX bit: the OS has turned on XSAVE (and so `xgetbv` may run).
const OSXSAVE: u32 = 1 << 27;
/// XCR0 bits: the OS saves the SSE and AVX register state.
const XCR0_SSE_AVX: u64 = 0b110;

/// The features `regs` lacks; "AVX state saved by Windows" when the OS does not save it.
fn missing_in(regs: &Regs) -> Vec<&'static str> {
    let mut missing: Vec<_> = FEATURES
        .iter()
        .filter(|(_, reg, bit)| reg.of(regs) & (1 << bit) == 0)
        .map(|(name, ..)| *name)
        .collect();
    if regs.leaf1_ecx & OSXSAVE == 0 || regs.xcr0 & XCR0_SSE_AVX != XCR0_SSE_AVX {
        missing.push("AVX state saved by Windows");
    }
    missing
}

#[cfg(target_arch = "x86_64")]
fn read() -> Regs {
    use std::arch::x86_64::{__cpuid, __cpuid_count};

    let max = __cpuid(0).eax;
    let max_ext = __cpuid(0x8000_0000).eax;
    let leaf1_ecx = __cpuid(1).ecx;
    let xcr0 = if leaf1_ecx & OSXSAVE != 0 {
        let (lo, hi): (u32, u32);
        // SAFETY: `xgetbv` with ECX = 0 reads XCR0; OSXSAVE says the OS allows it.
        unsafe {
            std::arch::asm!("xgetbv", in("ecx") 0, out("eax") lo, out("edx") hi, options(nomem, nostack, preserves_flags));
        }
        u64::from(hi) << 32 | u64::from(lo)
    } else {
        0
    };
    Regs {
        leaf1_ecx,
        leaf7_ebx: if max >= 7 { __cpuid_count(7, 0).ebx } else { 0 },
        ext1_ecx: if max_ext >= 0x8000_0001 {
            __cpuid(0x8000_0001).ecx
        } else {
            0
        },
        xcr0,
    }
}

/// The x86-64-v3 features this processor (or Windows) lacks.
#[cfg(target_arch = "x86_64")]
pub fn missing() -> Vec<&'static str> {
    missing_in(&read())
}

/// The error for a processor that lacks `missing`.
fn message(missing: &[&str]) -> String {
    format!(
        "This processor lacks {}. ReVIctory needs an x86-64-v3 processor with AVX2 \
         (Intel Haswell or AMD Zen or newer), as Xbox Series titles do.",
        missing.join(", ")
    )
}

/// Fails, and tells the user in a message box, when the processor cannot run ReVIctory.
#[cfg(all(windows, target_arch = "x86_64"))]
pub fn require() -> anyhow::Result<()> {
    use windows_sys::Win32::UI::WindowsAndMessaging::{MB_ICONERROR, MB_OK, MessageBoxW};

    let missing = missing();
    if missing.is_empty() {
        return Ok(());
    }
    let text = message(&missing);
    let wide = |s: &str| s.encode_utf16().chain([0]).collect::<Vec<u16>>();
    // SAFETY: both strings are NUL-terminated UTF-16 that outlive the call.
    unsafe {
        MessageBoxW(
            std::ptr::null_mut(),
            wide(&text).as_ptr(),
            wide("ReVIctory").as_ptr(),
            MB_OK | MB_ICONERROR,
        )
    };
    anyhow::bail!(text)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn all() -> Regs {
        Regs {
            leaf1_ecx: !0,
            leaf7_ebx: !0,
            ext1_ecx: !0,
            xcr0: XCR0_SSE_AVX,
        }
    }

    #[test]
    fn full_v3_misses_nothing() {
        assert!(missing_in(&all()).is_empty());
    }

    #[test]
    fn each_feature_is_reported() {
        for (name, reg, bit) in FEATURES {
            let mut regs = all();
            let field = match reg {
                Reg::Leaf1Ecx => &mut regs.leaf1_ecx,
                Reg::Leaf7Ebx => &mut regs.leaf7_ebx,
                Reg::Ext1Ecx => &mut regs.ext1_ecx,
            };
            *field &= !(1 << bit);
            assert_eq!(missing_in(&regs), [name]);
        }
    }

    #[test]
    fn avx_state_not_saved_is_reported() {
        let mut regs = all();
        regs.xcr0 = 0b010;
        assert_eq!(missing_in(&regs), ["AVX state saved by Windows"]);
        let mut regs = all();
        regs.leaf1_ecx &= !OSXSAVE;
        assert_eq!(missing_in(&regs), ["AVX state saved by Windows"]);
    }

    #[test]
    fn no_processor_info_misses_all() {
        assert_eq!(missing_in(&Regs::default()).len(), FEATURES.len() + 1);
    }

    #[test]
    fn message_names_the_missing_features() {
        let text = message(&["AVX2", "BMI2"]);
        assert!(text.contains("AVX2, BMI2"), "{text}");
        assert!(text.contains("x86-64-v3"), "{text}");
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn host_has_everything() {
        assert_eq!(missing(), Vec::<&str>::new());
    }
}
