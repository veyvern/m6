#[derive(Clone, Debug)]
pub struct GpuInfo {
    pub name: String,
    pub dedicated_gib: f32,
    pub budget_gib: f32,
    pub usage_gib: f32,
    pub live: bool,
}

impl Default for GpuInfo {
    fn default() -> Self {
        Self {
            name: "Unknown GPU".into(),
            dedicated_gib: 0.0,
            budget_gib: 0.0,
            usage_gib: 0.0,
            live: false,
        }
    }
}

#[cfg(windows)]
pub fn query_gpu_info() -> GpuInfo {
    use windows::core::Interface;
    use windows::Win32::Graphics::Dxgi::{
        CreateDXGIFactory1, IDXGIFactory1, IDXGIAdapter3, DXGI_ADAPTER_FLAG_SOFTWARE,
        DXGI_MEMORY_SEGMENT_GROUP_LOCAL, DXGI_QUERY_VIDEO_MEMORY_INFO,
    };

    let Ok(factory) = (unsafe { CreateDXGIFactory1::<IDXGIFactory1>() }) else {
        return GpuInfo::default();
    };

    let mut best: Option<(u64, GpuInfo)> = None;
    let mut index = 0u32;
    while let Ok(adapter1) = unsafe { factory.EnumAdapters1(index) } {
        index += 1;
        let Ok(desc) = (unsafe { adapter1.GetDesc1() }) else {
            continue;
        };
        if (desc.Flags & (DXGI_ADAPTER_FLAG_SOFTWARE.0 as u32)) != 0 {
            continue;
        }
        let dedicated = desc.DedicatedVideoMemory as u64;
        if best.as_ref().is_some_and(|(b, _)| dedicated <= *b) {
            continue;
        }
        let name_len = desc
            .Description
            .iter()
            .position(|&c| c == 0)
            .unwrap_or(desc.Description.len());
        let name = String::from_utf16_lossy(&desc.Description[..name_len])
            .trim()
            .to_string();

        let (budget_bytes, usage_bytes, live) = if let Ok(adapter3) = adapter1.cast::<IDXGIAdapter3>()
        {
            let mut info = DXGI_QUERY_VIDEO_MEMORY_INFO::default();
            if unsafe {
                adapter3.QueryVideoMemoryInfo(0, DXGI_MEMORY_SEGMENT_GROUP_LOCAL, &mut info)
            }
            .is_ok()
                && info.Budget > 0
            {
                (info.Budget, info.CurrentUsage, true)
            } else {
                (dedicated, 0, false)
            }
        } else {
            (dedicated, 0, false)
        };

        let gib = |b: u64| b as f32 / (1024.0 * 1024.0 * 1024.0);
        best = Some((
            dedicated,
            GpuInfo {
                name: if name.is_empty() {
                    GpuInfo::default().name
                } else {
                    name
                },
                dedicated_gib: gib(dedicated).max(0.5),
                budget_gib: gib(budget_bytes).max(0.5),
                usage_gib: gib(usage_bytes),
                live,
            },
        ));
    }

    best.map(|(_, g)| g).unwrap_or_default()
}

#[cfg(not(windows))]
pub fn query_gpu_info() -> GpuInfo {
    GpuInfo::default()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dxgi_query_returns_valid_gpu_info() {
        let info = query_gpu_info();
        assert!(!info.name.is_empty());
        assert!(info.dedicated_gib >= 0.5);
        assert!(info.budget_gib >= 0.5);
    }
}
