//! Getting a picture into Depth Anything V2 and its depth out, as the published export documents
//! it: the picture resized with its shape kept so the shorter side is [`SHORT_SIDE`] and both
//! sides are whole multiples of the model's 14-pixel patch, each channel scaled to 0..1 and
//! normalised with the ImageNet mean and deviation. The model answers one relative value per
//! pixel of what it read, larger where the surface is nearer, which is resized back to the
//! picture and scaled to 0..1 over its own range. Plain arithmetic: the model is behind
//! [`DepthModel`], so the recipe is tested without it.

use craft_ai_core::AiError;

use crate::resample::weights;

/// The shorter side the model reads, as its publisher trained and exported it.
pub const SHORT_SIDE: usize = 518;
/// The longest side the model reads: a long, thin picture is read at a shorter short side rather
/// than with more patches, so its time stays near that of a squarer one.
pub const LONG_SIDE: usize = 2 * SHORT_SIDE;
/// The model's patch: both sides it reads are whole multiples of it.
pub const PATCH: usize = 14;

const MEAN: [f32; 3] = [0.485, 0.456, 0.406];
const STD: [f32; 3] = [0.229, 0.224, 0.225];

/// The depth model: one `[1, 3, h, w]` input, one `[1, h, w]` output.
pub trait DepthModel {
    fn depth(&mut self, input: Vec<f32>, h: usize, w: usize) -> Result<Vec<f32>, AiError>;
}

/// The size the model reads a `w` × `h` picture at: its shape kept, the shorter side
/// [`SHORT_SIDE`] unless that would make the longer side over [`LONG_SIDE`], each side rounded to
/// a whole number of patches and at least one.
pub fn model_size(w: usize, h: usize) -> (usize, usize) {
    let (short, long) = (w.min(h).max(1) as f64, w.max(h).max(1) as f64);
    let scale = (SHORT_SIDE as f64 / short).min(LONG_SIDE as f64 / long);
    let side = |v: usize| ((v as f64 * scale / PATCH as f64).round() as usize).max(1) * PATCH;
    (side(w), side(h))
}

fn too_large() -> AiError {
    AiError::invalid("The picture is too large to measure its depth.")
}

/// A zeroed buffer, or a plain error when that much memory cannot be had.
fn zeroed(len: Option<usize>) -> Result<Vec<f32>, AiError> {
    let len = len.ok_or_else(too_large)?;
    let mut v = Vec::new();
    v.try_reserve_exact(len).map_err(|_| too_large())?;
    v.resize(len, 0.0);
    Ok(v)
}

/// `src` (`w` × `h`, `c` interleaved channels) resized to `dw` × `dh` with the antialiased
/// triangle filter. The pass along the longer side runs second, so the buffer between the passes
/// stays small for a long, thin picture.
fn resize<T: Copy + Into<f32>>(
    src: &[T],
    (w, h, c): (usize, usize, usize),
    (dw, dh): (usize, usize),
) -> Result<Vec<f32>, AiError> {
    let at = |i: usize| src.get(i).map_or(0.0, |v| (*v).into());
    let (wx, wy) = (weights(w, dw), weights(h, dh));
    let mut out = zeroed(dw.checked_mul(dh).and_then(|n| n.checked_mul(c)))?;
    if h <= w {
        let mut middle = zeroed(h.checked_mul(dw).and_then(|n| n.checked_mul(c)))?;
        for y in 0..h {
            for (ox, (lo, ws)) in wx.iter().enumerate() {
                for ch in 0..c {
                    let v: f32 = ws
                        .iter()
                        .enumerate()
                        .map(|(k, wt)| wt * at(((y * w) + lo + k) * c + ch))
                        .sum();
                    if let Some(m) = middle.get_mut((y * dw + ox) * c + ch) {
                        *m = v;
                    }
                }
            }
        }
        for (oy, (lo, ws)) in wy.iter().enumerate() {
            for ox in 0..dw {
                for ch in 0..c {
                    let v: f32 = ws
                        .iter()
                        .enumerate()
                        .map(|(k, wt)| {
                            wt * middle
                                .get(((lo + k) * dw + ox) * c + ch)
                                .copied()
                                .unwrap_or(0.0)
                        })
                        .sum();
                    if let Some(o) = out.get_mut((oy * dw + ox) * c + ch) {
                        *o = v;
                    }
                }
            }
        }
    } else {
        let mut middle = zeroed(dh.checked_mul(w).and_then(|n| n.checked_mul(c)))?;
        for (oy, (lo, ws)) in wy.iter().enumerate() {
            for x in 0..w {
                for ch in 0..c {
                    let v: f32 = ws
                        .iter()
                        .enumerate()
                        .map(|(k, wt)| wt * at(((lo + k) * w + x) * c + ch))
                        .sum();
                    if let Some(m) = middle.get_mut((oy * w + x) * c + ch) {
                        *m = v;
                    }
                }
            }
        }
        for oy in 0..dh {
            for (ox, (lo, ws)) in wx.iter().enumerate() {
                for ch in 0..c {
                    let v: f32 = ws
                        .iter()
                        .enumerate()
                        .map(|(k, wt)| {
                            wt * middle
                                .get((oy * w + lo + k) * c + ch)
                                .copied()
                                .unwrap_or(0.0)
                        })
                        .sum();
                    if let Some(o) = out.get_mut((oy * dw + ox) * c + ch) {
                        *o = v;
                    }
                }
            }
        }
    }
    Ok(out)
}

/// An 8-bit RGB picture (`w` × `h`, row by row) as the model's input at `dw` × `dh`:
/// `[3, dh, dw]` floats, channel first.
pub fn preprocess(
    rgb: &[u8],
    (w, h): (usize, usize),
    (dw, dh): (usize, usize),
) -> Result<Vec<f32>, AiError> {
    let enough = w
        .checked_mul(h)
        .and_then(|n| n.checked_mul(3))
        .is_some_and(|n| n > 0 && rgb.len() >= n);
    if !enough {
        return Err(AiError::invalid(
            "The picture does not have the pixels it says it has.",
        ));
    }
    let small = resize(rgb, (w, h, 3), (dw, dh))?;
    let mut out = zeroed(Some(3 * dw * dh))?;
    for (i, px) in small.as_chunks::<3>().0.iter().enumerate() {
        for (c, v) in px.iter().enumerate() {
            // Rounded to 8 bits first, as an image library hands the export its input.
            let value = v.round().clamp(0.0, 255.0) / 255.0;
            if let Some(o) = out.get_mut(c * dw * dh + i) {
                *o = (value - MEAN[c]) / STD[c];
            }
        }
    }
    Ok(out)
}

/// The model's answer (`dw` × `dh`) as depth over the `w` × `h` picture, 0 the farthest and 1 the
/// nearest it found. An answer of the wrong size is refused; a flat one is all zero.
pub fn postprocess(
    depth: &[f32],
    (dw, dh): (usize, usize),
    (w, h): (usize, usize),
) -> Result<Vec<f32>, AiError> {
    if depth.len() != dw * dh {
        return Err(AiError::invalid(
            "The depth model answered at the wrong size.",
        ));
    }
    let finite = |v: &&f32| v.is_finite();
    let lo = depth
        .iter()
        .filter(finite)
        .copied()
        .fold(f32::INFINITY, f32::min);
    let hi = depth
        .iter()
        .filter(finite)
        .copied()
        .fold(f32::NEG_INFINITY, f32::max);
    let range = hi - lo;
    let mut out = resize(depth, (dw, dh, 1), (w, h))?;
    for v in &mut out {
        *v = if range > 0.0 && v.is_finite() {
            ((*v - lo) / range).clamp(0.0, 1.0)
        } else {
            0.0
        };
    }
    Ok(out)
}

/// The whole recipe: the picture's depth, 0..1 per pixel, at its own size.
pub fn depth(
    rgb: &[u8],
    w: usize,
    h: usize,
    model: &mut dyn DepthModel,
) -> Result<Vec<f32>, AiError> {
    let (dw, dh) = model_size(w, h);
    let input = preprocess(rgb, (w, h), (dw, dh))?;
    let answer = model.depth(input, dh, dw)?;
    postprocess(&answer, (dw, dh), (w, h))
}
