use super::*;
use craft_ai_core::{ErrorKind, Request};

use pipeline::{DepthModel, PATCH, SHORT_SIDE, model_size};

/// A model that is never asked: a run that reaches it fails the test.
struct Unused;

impl DepthModel for Unused {
    fn depth(&mut self, _: Vec<f32>, _: usize, _: usize) -> Result<Vec<f32>, AiError> {
        panic!("the depth model was run")
    }
}

/// A model that answers a ramp, nearer to the right, and remembers the size it was asked at.
#[derive(Default)]
struct NearerToTheRight {
    asked: Option<(usize, usize)>,
}

impl DepthModel for NearerToTheRight {
    fn depth(&mut self, input: Vec<f32>, h: usize, w: usize) -> Result<Vec<f32>, AiError> {
        assert_eq!(input.len(), 3 * h * w);
        self.asked = Some((w, h));
        Ok((0..h * w).map(|i| (i % w) as f32 * 3.0 + 7.0).collect())
    }
}

/// A model that answers the same value everywhere.
struct Flat;

impl DepthModel for Flat {
    fn depth(&mut self, _: Vec<f32>, h: usize, w: usize) -> Result<Vec<f32>, AiError> {
        Ok(vec![4.2; h * w])
    }
}

/// A grey `w` × `h` PNG.
fn grey_png(w: u32, h: u32) -> Vec<u8> {
    let mut out = Vec::new();
    {
        let mut enc = png::Encoder::new(&mut out, w, h);
        enc.set_color(ColorType::Rgb);
        enc.set_depth(BitDepth::Eight);
        let mut writer = enc.write_header().unwrap();
        writer
            .write_image_data(&vec![128u8; (w * h * 3) as usize])
            .unwrap();
    }
    out
}

/// The answer PNG's size, bit depth and samples.
fn read_answer(out: &[Output]) -> (u32, u32, BitDepth, Vec<u16>) {
    let Payload::Inline { data, .. } = &out[0].payload else {
        panic!("not inline")
    };
    let mut reader = png::Decoder::new(std::io::Cursor::new(data.clone()))
        .read_info()
        .unwrap();
    let mut buf = vec![0; reader.output_buffer_size().unwrap()];
    let frame = reader.next_frame(&mut buf).unwrap();
    let samples = buf[..frame.buffer_size()]
        .as_chunks::<2>()
        .0
        .iter()
        .map(|b| u16::from_be_bytes(*b))
        .collect();
    (frame.width, frame.height, frame.bit_depth, samples)
}

fn request(png: Vec<u8>) -> Request {
    Request::new(CapabilityId::parse(CAPABILITY).unwrap()).with_input(
        InputRole::Source,
        Payload::inline("image/png", png).unwrap(),
    )
}

#[test]
fn a_request_without_a_picture_is_refused_before_the_model_runs() {
    let mut model = Loaded::new(Unused);
    let r = Request::new(CapabilityId::parse(CAPABILITY).unwrap());
    let e = model.run(&r, &RunContext::detached()).unwrap_err();
    assert_eq!(e.kind, ErrorKind::InvalidRequest);
}

#[test]
fn the_model_reads_the_picture_in_its_own_shape() {
    for (w, h) in [(1280, 850), (850, 1280), (300, 300), (4000, 600)] {
        let (dw, dh) = model_size(w, h);
        assert!(
            dw % PATCH == 0 && dh % PATCH == 0,
            "{w}×{h} is read at whole patches ({dw}×{dh})"
        );
        assert!(
            dw.min(dh) <= SHORT_SIDE + PATCH,
            "{w}×{h} is read no larger than the model was trained at ({dw}×{dh})"
        );
        let (shape, read) = (w as f32 / h as f32, dw as f32 / dh as f32);
        if w.max(h) <= 2 * w.min(h) {
            assert!(
                (read / shape - 1.0).abs() < 0.05,
                "{w}×{h} keeps its shape ({dw}×{dh})"
            );
        } else {
            assert!(read > 1.5, "a long picture is still read long ({dw}×{dh})");
        }
    }
}

#[test]
fn the_answer_is_the_picture_size_with_nearer_brighter() {
    let mut model = Loaded::new(NearerToTheRight::default());
    let out = model
        .run(&request(grey_png(90, 60)), &RunContext::detached())
        .unwrap();
    let (w, h, depth, samples) = read_answer(&out);
    assert_eq!((w, h, depth), (90, 60, BitDepth::Sixteen));
    let column = |x: usize| (0..60).map(|y| u32::from(samples[y * 90 + x])).sum::<u32>() / 60;
    assert!(
        column(5) < column(45) && column(45) < column(85),
        "nearer is brighter, left to right"
    );
    assert!(
        column(85) > 60_000 && column(5) < 5_000,
        "the nearest and farthest span the range"
    );
    assert!(
        model.model.asked.is_some_and(|(mw, mh)| mw > mh),
        "the wide picture was read wide"
    );
}

#[test]
fn a_flat_answer_gives_an_even_map_not_noise() {
    let mut model = Loaded::new(Flat);
    let out = model
        .run(&request(grey_png(40, 30)), &RunContext::detached())
        .unwrap();
    let (_, _, _, samples) = read_answer(&out);
    assert!(
        samples.windows(2).all(|p| p[0] == p[1]),
        "one value everywhere"
    );
}

#[test]
fn an_answer_of_the_wrong_size_is_refused() {
    let e = pipeline::postprocess(&[0.0; 10], (4, 4), (8, 8)).unwrap_err();
    assert_eq!(e.kind, ErrorKind::InvalidRequest);
}

#[test]
fn an_answer_over_the_inline_limit_is_refused_in_words() {
    let limits = Limits {
        max_inline_bytes: 100,
        ..Limits::default()
    };
    assert!(answer(vec![0; 100], &limits).is_ok());
    let e = answer(vec![0; 101], &limits).unwrap_err();
    assert_eq!(e.kind, ErrorKind::InvalidRequest);
    assert!(e.message.contains("101 bytes"), "{}", e.message);
}

#[test]
fn loading_another_file_or_a_broken_one_says_what_to_do() {
    let dir = tempfile::tempdir().unwrap();
    let Err(e) = DepthRunner.load(&dir.path().join(FILE)) else {
        panic!("loaded a missing file")
    };
    assert!(e.message.contains("Set up AI"), "{}", e.message);
    std::fs::write(dir.path().join("other.onnx"), b"x").unwrap();
    let Err(e) = DepthRunner.load(&dir.path().join("other.onnx")) else {
        panic!("loaded another file")
    };
    assert!(e.message.contains(FILE), "{}", e.message);
    std::fs::write(dir.path().join(FILE), b"not a model").unwrap();
    assert!(
        DepthRunner.load(&dir.path().join(FILE)).is_err(),
        "a file that is not a model is refused"
    );
}
