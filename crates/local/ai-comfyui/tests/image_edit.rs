//! An `image.edit` workflow: one picture and an instruction in, the edited picture out (a
//! FLUX.2 klein edit graph loads the picture through `LoadImage` as its reference). The picture
//! is required, read and checked by its bytes like an inpaint source, and uploaded before the
//! graph is queued. Scripted localhost servers and temporary folders only.
mod media_support;
#[path = "../../../api/ai-openai/tests/support/mod.rs"]
mod support;

use craft_ai_comfyui::{ComfyConfig, ComfyProvider, Workflow, WorkflowLibrary, WorkflowSpec};
use craft_ai_core::capability::CapabilityId;
use craft_ai_core::model::InputRole;
use craft_ai_core::payload::Payload;
use craft_ai_core::{ErrorKind, Provider, Request};
use serde_json::{Value, json};
use support::{Reply, Server};

const PNG: &[u8] = b"\x89PNG\r\n\x1a\nimage body";

fn graph() -> Value {
    json!({
        "1":{"class_type":"CLIPTextEncode","inputs":{"text":"old"}},
        "2":{"class_type":"LoadImage","inputs":{"image":"saved-picture.png"}},
        "3":{"class_type":"VAEEncode","inputs":{"pixels":["2",0]}},
        "4":{"class_type":"ReferenceLatent","inputs":{"conditioning":["1",0],"latent":["3",0]}},
        "5":{"class_type":"KSampler","inputs":{"positive":["4",0],"latent_image":["3",0]}},
        "6":{"class_type":"SaveImage","inputs":{"images":["5",0],"filename_prefix":"edit"}}
    })
}

/// A stored `image.edit` spec over [`graph`], with `extra` fields added or replaced.
fn spec(extra: Value) -> Vec<u8> {
    let mut v = json!({
        "id":"klein-edit", "capability":"image.edit", "graph":graph(),
        "prompt":{"node":"1","class_type":"CLIPTextEncode","input":"text"},
        "output_node":"6"
    });
    v.as_object_mut()
        .unwrap()
        .extend(extra.as_object().unwrap().clone());
    serde_json::to_vec(&v).unwrap()
}

fn picture() -> Value {
    json!({"source":{"node":"2","class_type":"LoadImage","input":"image"}})
}

fn workflow() -> Workflow {
    WorkflowSpec::parse(&spec(picture()), None)
        .unwrap()
        .to_workflow()
        .unwrap()
}

/// A scripted ComfyUI with the edit nodes installed that accepts uploads to the scratch area.
fn edit_server() -> Server {
    Server::start(|r| {
        match r.path.as_str() {
        "/system_stats" => Reply::Json(200, "{}".into()),
        "/object_info" => Reply::Json(
            200,
            json!({
                "CLIPTextEncode":{"input":{"required":{"text":["STRING",{}]}}},
                "LoadImage":{"input":{"required":{"image":[["saved-picture.png"],{"image_upload":true}]}}},
                "VAEEncode":{"input":{"required":{"pixels":["IMAGE",{}]}}},
                "ReferenceLatent":{"input":{"required":{"conditioning":["CONDITIONING",{}]},"optional":{"latent":["LATENT",{}]}}},
                "KSampler":{"input":{"required":{"positive":["CONDITIONING",{}],"latent_image":["LATENT",{}]}}},
                "SaveImage":{"input":{"required":{"images":["IMAGE",{}],"filename_prefix":["STRING",{}]}}}
            })
            .to_string(),
        ),
        "/upload/image" => Reply::Json(
            200,
            json!({"name":"returned-picture.png","subfolder":"","type":"temp"}).to_string(),
        ),
        "/prompt" => Reply::Json(200, r#"{"prompt_id":"edit-job"}"#.into()),
        _ => Reply::Json(404, "{}".into()),
    }
    })
}

fn provider(server: &Server) -> ComfyProvider {
    ComfyProvider::new(
        ComfyConfig::new(server.url.trim_end_matches("/v1"))
            .with_max_upload_bytes(4096)
            .with_workflow(workflow()),
    )
    .unwrap()
}

fn edit(image: Option<Payload>) -> Request {
    let request = Request::new(CapabilityId::parse("image.edit").unwrap()).with_input(
        InputRole::Prompt,
        Payload::text("print the words into the cloth"),
    );
    match image {
        Some(image) => request.with_input(InputRole::Source, image),
        None => request,
    }
}

fn has(body: &[u8], needle: &[u8]) -> bool {
    body.windows(needle.len()).any(|w| w == needle)
}

#[test]
fn the_picture_is_uploaded_before_the_graph_is_queued() {
    let server = edit_server();
    let p = provider(&server);
    let png = Payload::inline("image/png", PNG.to_vec()).unwrap();
    media_support::submit(&p, "klein-edit", &edit(Some(png))).unwrap();
    let recorded = server.recorded();
    let sent: Vec<&str> = recorded
        .iter()
        .map(|r| r.path.as_str())
        .filter(|path| matches!(*path, "/upload/image" | "/prompt"))
        .collect();
    assert_eq!(sent, ["/upload/image", "/prompt"]);
    let upload = recorded.iter().find(|r| r.path == "/upload/image").unwrap();
    assert!(has(&upload.body, PNG), "the picture's bytes were sent");
    let graph = &recorded
        .iter()
        .find(|r| r.path == "/prompt")
        .unwrap()
        .body_json()["prompt"];
    assert_eq!(graph["2"]["inputs"]["image"], "returned-picture.png [temp]");
    assert_eq!(
        graph["1"]["inputs"]["text"],
        "print the words into the cloth"
    );
}

#[test]
fn an_edit_workflow_refuses_a_request_without_a_picture() {
    let server = edit_server();
    let p = provider(&server);
    let models = p.models().unwrap();
    let spec = &models[0].capabilities[0];
    assert_eq!(spec.capability.as_str(), "image.edit");
    assert_eq!(spec.accepts.get(&InputRole::Source), Some(&1));
    assert!(spec.requires.contains(&InputRole::Source));
    let before = server.count();
    let error = media_support::submit(&p, "klein-edit", &edit(None)).unwrap_err();
    assert_eq!(error.kind, ErrorKind::InvalidRequest, "{error:?}");
    assert_eq!(server.count(), before, "nothing reaches ComfyUI");
}

#[test]
fn a_stored_edit_workflow_keeps_its_picture_binding() {
    let dir = tempfile::tempdir().unwrap();
    let lib = WorkflowLibrary::at(dir.path().join("workflows")).unwrap();
    lib.save(&WorkflowSpec::parse(&spec(picture()), None).unwrap())
        .unwrap();
    let loaded = lib.load().unwrap();
    assert_eq!(loaded.len(), 1);
    assert_eq!(loaded[0].capability().as_str(), "image.edit");
    assert!(loaded[0].needs_uploads());
}

#[test]
fn an_edit_workflow_needs_exactly_a_connected_picture_loader() {
    let to_workflow =
        |extra: Value| WorkflowSpec::parse(&spec(extra), None).and_then(|s| s.to_workflow());
    assert!(to_workflow(json!({})).is_err(), "no picture binding");
    let mut with_mask = picture().as_object().unwrap().clone();
    with_mask.insert(
        "mask".into(),
        json!({"node":"2","class_type":"LoadImage","input":"image"}),
    );
    assert!(to_workflow(with_mask.into()).is_err(), "a mask binding");
    let mut stray = graph();
    stray.as_object_mut().unwrap().insert(
        "7".into(),
        json!({"class_type":"LoadImage","inputs":{"image":"unused.png"}}),
    );
    let mut unconnected = picture();
    unconnected["source"]["node"] = json!("7");
    unconnected["graph"] = stray;
    assert!(
        to_workflow(unconnected).is_err(),
        "a loader that feeds nothing"
    );
}

#[test]
fn a_picture_that_is_not_the_image_it_claims_is_never_uploaded() {
    let dir = tempfile::tempdir().unwrap();
    let write = |name: &str, bytes: &[u8]| {
        let path = dir.path().join(name);
        std::fs::write(&path, bytes).unwrap();
        path
    };
    let secrets = write("notes.png", b"the password is hunter2");
    let wrong_kind = write("photo.png", b"\xff\xd8\xff\xe0 jpeg body");
    let empty = write("empty.png", b"");
    let mut big = PNG.to_vec();
    big.resize(5000, 7);
    let big = write("big.png", &big);
    for (why, bad) in media_support::invalid_image_cases(&secrets, &wrong_kind, &empty, Some(&big))
    {
        let server = edit_server();
        let p = provider(&server);
        let error = media_support::submit(&p, "klein-edit", &edit(Some(bad))).unwrap_err();
        assert!(
            matches!(
                error.kind,
                ErrorKind::InvalidRequest | ErrorKind::Unsupported
            ),
            "{why}: {error:?}"
        );
        assert!(
            !format!("{error:?}").contains("hunter2"),
            "{why}: the file content is not repeated"
        );
        let recorded = server.recorded();
        assert!(
            !recorded
                .iter()
                .any(|r| matches!(r.path.as_str(), "/upload/image" | "/prompt")),
            "{why}: nothing is sent"
        );
    }
}
