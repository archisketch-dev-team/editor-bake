//! GLIM 패커(`upstream/src/pack.rs`)를 그대로 가져와 C 함수(`uvpacker_*`)만 내보낸다.
//! 굽기 엔진(Vulkan·Slang)과 따로 빌드되므로 Blender 이미지에 UV 배치만 넣을 수 있다.
#[path = "../../upstream/src/pack.rs"]
#[allow(dead_code)]
mod pack;
pub use pack::*;
