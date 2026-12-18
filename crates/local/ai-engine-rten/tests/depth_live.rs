//! The real Depth Anything V2 Small file through the real runner. Skipped unless
//! `CRAFT_TEST_DEPTH_ONNX` names the catalogue's `depth-anything-v2-small.onnx`.

use std::path::PathBuf;
use std::sync::Arc;
use std::time::Duration;

use craft_ai_core::{CapabilityId, ErrorKind, InputRole, Payload, Request};
use craft_ai_engine::testing::check_runner_paced;
use craft_ai_engine::{ModelRunner, RunContext};
use craft_ai_engine_rten::depth::DepthRunner;

fn weights() -> Option<PathBuf> {
    Some(PathBuf::from(std::env::var_os("CRAFT_TEST_DEPTH_ONNX")?))
}

/// A `w` × `h` PNG of a tiled floor running away from the camera: rows of tiles that get thinner
/// and narrower towards the top, under a plain sky.
fn floor_png(w: u32, h: u32) -> Vec<u8> {
    let horizon = h as f32 * 0.35;
    let mut pixels = Vec::with_capacity((w * h * 3) as usize);
    for y in 0..h {
        for x in 0..w {
            let fy = y as f32;
            let px: [u8; 3] = if fy < horizon {
                [190, 210, 235]
            } else {
                // Distance along the floor grows as the row nears the horizon.
                let d = 40.0 / (fy - horizon + 1.0);
                let across = (x as f32 - w as f32 / 2.0) * d / 10.0;
                if ((d * 4.0) as i32 + across.floor() as i32) % 2 == 0 {
                    [70, 60, 55]
                } else {
                    [215, 205, 190]
                }
            };
            pixels.extend_from_slice(&px);
        }
    }
    let mut out = Vec::new();
    {
        let mut enc = png::Encoder::new(&mut out, w, h);
        enc.set_color(png::ColorType::Rgb);
        enc.set_depth(png::BitDepth::Eight);
        let mut writer = enc.write_header().unwrap();
        writer.write_image_data(&pixels).unwrap();
    }
    out
}

fn request(png: Vec<u8>) -> Request {
    Request::new(CapabilityId::parse("image.depth").unwrap()).with_input(
        InputRole::Source,
        Payload::inline("image/png", png).unwrap(),
    )
}

/// The floor at the bottom of the picture is nearer than the floor near the horizon.
#[test]
#[ignore = "needs the real Depth Anything V2 Small file; see the module docs"]
fn the_real_model_sees_the_near_floor_as_nearer() {
    let Some(weights) = weights() else {
        eprintln!("skipped: CRAFT_TEST_DEPTH_ONNX is not set");
        return;
    };
    let mut model = DepthRunner.load(&weights).unwrap();
    let started = std::time::Instant::now();
    let out = model
        .run(&request(floor_png(960, 640)), &RunContext::detached())
        .unwrap();
    eprintln!("measured in {:?}", started.elapsed());
    let Payload::Inline { data, .. } = &out[0].payload else {
        panic!("an inline depth map is expected")
    };
    let mut reader = png::Decoder::new(std::io::Cursor::new(data))
        .read_info()
        .unwrap();
    let mut buffer = vec![0; reader.output_buffer_size().unwrap()];
    let frame = reader.next_frame(&mut buffer).unwrap();
    assert_eq!(
        (frame.width, frame.height, frame.bit_depth),
        (960, 640, png::BitDepth::Sixteen)
    );
    let row = |y: usize| {
        (0..960)
            .map(|x| {
                u64::from(u16::from_be_bytes([
                    buffer[(y * 960 + x) * 2],
                    buffer[(y * 960 + x) * 2 + 1],
                ]))
            })
            .sum::<u64>()
            / 960
    };
    assert!(
        row(620) > row(260),
        "near floor {} vs far floor {}",
        row(620),
        row(260)
    );
}

/// The shared conformance suite with the real file: a job's whole life, Cancel, a refused
/// request, a second job.
#[test]
#[ignore = "needs the real Depth Anything V2 Small file; see the module docs"]
fn the_real_runner_passes_the_shared_checks() {
    let Some(weights) = weights() else {
        eprintln!("skipped: CRAFT_TEST_DEPTH_ONNX is not set");
        return;
    };
    let good = request(floor_png(320, 240));
    let bad = Request::new(CapabilityId::parse("image.depth").unwrap());
    check_runner_paced(
        Arc::new(DepthRunner),
        &weights,
        &good,
        &bad,
        ErrorKind::InvalidRequest,
        Duration::from_millis(100),
    )
    .unwrap();
}
