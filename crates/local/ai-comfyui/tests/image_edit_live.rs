//! The `image.edit` route against a real local ComfyUI with FLUX.2 klein 4B (Apache 2.0): the
//! picture is the starting point and the reference, so a gentle edit keeps its layout. Live only:
//! set `CRAFT_TEST_COMFYUI_URL` (for example `http://127.0.0.1:8188`) and `CRAFT_TEST_EDIT_IMAGE`
//! (a PNG whose sides are multiples of 16), then run with `--ignored`. Set `CRAFT_TEST_EDIT_OUT`
//! to keep the edited picture.
use std::io::Cursor;
use std::time::Duration;

use craft_ai_comfyui::{Binding, ComfyConfig, ComfyProvider, Workflow};
use craft_ai_core::capability::CapabilityId;
use craft_ai_core::job::{Event, JobState, Output};
use craft_ai_core::model::InputRole;
use craft_ai_core::payload::Payload;
use craft_ai_core::{JobId, Provider, Request};
use serde_json::json;

/// FLUX.2 klein 4B distilled, four steps, starting from the picture (denoise 0.65) with the
/// picture also as its reference.
fn graph() -> serde_json::Value {
    json!({
        "1":{"class_type":"UNETLoader","inputs":{"unet_name":"flux-2-klein-4b-fp8.safetensors","weight_dtype":"default"}},
        "2":{"class_type":"CLIPLoader","inputs":{"clip_name":"qwen_3_4b.safetensors","type":"flux2","device":"default"}},
        "3":{"class_type":"VAELoader","inputs":{"vae_name":"flux2-vae.safetensors"}},
        "4":{"class_type":"LoadImage","inputs":{"image":"placeholder.png"}},
        "5":{"class_type":"GetImageSize","inputs":{"image":["4",0]}},
        "6":{"class_type":"VAEEncode","inputs":{"pixels":["4",0],"vae":["3",0]}},
        "7":{"class_type":"CLIPTextEncode","inputs":{"text":"placeholder","clip":["2",0]}},
        "8":{"class_type":"ConditioningZeroOut","inputs":{"conditioning":["7",0]}},
        "9":{"class_type":"ReferenceLatent","inputs":{"conditioning":["7",0],"latent":["6",0]}},
        "10":{"class_type":"ReferenceLatent","inputs":{"conditioning":["8",0],"latent":["6",0]}},
        "11":{"class_type":"CFGGuider","inputs":{"model":["1",0],"positive":["9",0],"negative":["10",0],"cfg":1.0}},
        "12":{"class_type":"KSamplerSelect","inputs":{"sampler_name":"euler"}},
        "13":{"class_type":"RandomNoise","inputs":{"noise_seed":7}},
        "14":{"class_type":"Flux2Scheduler","inputs":{"steps":4,"width":["5",0],"height":["5",1]}},
        "15":{"class_type":"SplitSigmasDenoise","inputs":{"sigmas":["14",0],"denoise":0.65}},
        "16":{"class_type":"SamplerCustomAdvanced","inputs":{"noise":["13",0],"guider":["11",0],"sampler":["12",0],"sigmas":["15",1],"latent_image":["6",0]}},
        "17":{"class_type":"VAEDecode","inputs":{"samples":["16",0],"vae":["3",0]}},
        "18":{"class_type":"PreviewImage","inputs":{"images":["17",0]}}
    })
}

fn workflow() -> Workflow {
    Workflow::import_edit(
        "flux2-klein-edit",
        graph(),
        Binding::new("7", "CLIPTextEncode", "text"),
        "18",
        Binding::new("4", "LoadImage", "image"),
    )
    .unwrap()
}

/// Polls until the job ends and returns the picture it produced, or panics on failure or a
/// timeout.
fn picture_of(provider: &ComfyProvider, id: &JobId) -> Vec<u8> {
    for _ in 0..1600 {
        let snap = provider.poll(id).unwrap();
        if let JobState::Failed { error } = &snap.state {
            panic!("edit failed: {error:?}");
        }
        let picture = snap.events.into_iter().find_map(|e| match e {
            Event::Output(Output {
                payload: Payload::Inline { data, .. },
                ..
            }) => Some(data),
            _ => None,
        });
        if let Some(picture) = picture {
            return picture;
        }
        std::thread::sleep(Duration::from_millis(150));
    }
    panic!("timed out");
}

/// The picture's size and its RGB samples.
fn rgb(png_bytes: &[u8]) -> ((u32, u32), Vec<u8>) {
    let mut decoder = png::Decoder::new(Cursor::new(png_bytes));
    decoder.set_transformations(png::Transformations::normalize_to_color8());
    let mut reader = decoder.read_info().unwrap();
    let mut buffer = vec![0; reader.output_buffer_size().unwrap()];
    let frame = reader.next_frame(&mut buffer).unwrap();
    let channels = frame.color_type.samples();
    let samples = buffer[..frame.buffer_size()]
        .chunks(channels)
        .flat_map(|p| p[..3].to_vec())
        .collect();
    ((frame.width, frame.height), samples)
}

/// A gentle edit comes back at the picture's size, changed but still close to it.
#[test]
#[ignore = "requires a running local ComfyUI with FLUX.2 klein 4B"]
fn a_gentle_edit_keeps_the_picture_and_changes_its_surface() {
    let url = std::env::var("CRAFT_TEST_COMFYUI_URL").expect("local server address");
    let image =
        std::fs::read(std::env::var("CRAFT_TEST_EDIT_IMAGE").expect("test picture path")).unwrap();
    let provider = ComfyProvider::new(
        ComfyConfig::new(url)
            .with_max_upload_bytes(32 << 20)
            .with_workflow(workflow()),
    )
    .unwrap();
    let model = provider.models().unwrap()[0].id.clone();
    let request = Request::new(CapabilityId::parse("image.edit").unwrap())
        .with_input(
            InputRole::Prompt,
            Payload::text(
                "Make the white lettering look screen-printed onto the silk: the ink follows the \
                 folds and picks up the sheen. Keep every letter's shape and position.",
            ),
        )
        .with_input(
            InputRole::Source,
            Payload::inline("image/png", image.clone()).unwrap(),
        );
    let id = provider.submit(&model, &request).unwrap();
    let edited = picture_of(&provider, &id);
    if let Ok(out) = std::env::var("CRAFT_TEST_EDIT_OUT") {
        std::fs::write(out, &edited).unwrap();
    }
    let (size_in, before) = rgb(&image);
    let (size_out, after) = rgb(&edited);
    assert_eq!(size_out, size_in, "the edit keeps the picture's size");
    let mean_change = before
        .iter()
        .zip(&after)
        .map(|(a, b)| f64::from(a.abs_diff(*b)))
        .sum::<f64>()
        / before.len() as f64;
    println!("{size_out:?}: mean change {mean_change:.1} of 255");
    assert!(mean_change > 0.5, "the picture changed");
    assert!(mean_change < 40.0, "the picture is still the same picture");
}

/// Every step of the FLUX.2 klein edit graph is one of ComfyUI's own, so running it on this
/// computer needs no agreement to send the picture anywhere.
#[test]
fn the_klein_edit_graph_keeps_the_picture_on_this_computer() {
    assert_eq!(workflow().unknown_steps(), Vec::<String>::new());
}
