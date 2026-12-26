// tinyasr-server: OpenAI-compatible /v1/audio/transcriptions over the tinyasr library.
//
//   POST /v1/audio/transcriptions   multipart form: file=<16 kHz mono WAV> [model=... response_format=...]
//                                   -> {"text": "...", "language": "en", "duration": 8.8}
//   GET  /health                    -> {"ok": true}
//   GET  /                          -> loaded packs, languages, library version
//
// Language is auto-detected per request with tinylid over the union of the loaded packs'
// languages. Packs are every models/*.tzf in the working directory's models/ dir.
//
// Usage: tinyasr-server [port]   (default 8095; models/ resolved next to the binary's cwd)

use std::io::{Read, Write};
use std::net::{TcpListener, TcpStream};
use std::sync::Arc;
use std::time::Instant;
use tinyasr::{lid, Models, Transcription};

struct Pack {
    models: Models,
    langs: Vec<String>,
}

struct Server {
    packs: Vec<Pack>,
    lid: lid::Model,
}

fn main() {
    let port: u16 = std::env::args()
        .nth(1)
        .and_then(|s| s.parse().ok())
        .unwrap_or(8095);

    let mut packs = Vec::new();
    let entries = std::fs::read_dir("models").expect("models/ dir missing (run next to models/)");
    let mut tzf: Vec<_> = entries
        .filter_map(|e| e.ok())
        .map(|e| e.path())
        .filter(|p| p.extension().is_some_and(|x| x == "tzf"))
        .collect();
    tzf.sort();
    for path in &tzf {
        let mut models = Models::load_file(path, "models/silero_vad.onnx")
            .unwrap_or_else(|e| panic!("{}: {e}", path.display()));
        models.set_threads(4);
        let _ = models.set_para_file(Some(std::path::Path::new("models/tinypar.tpar")));
        let langs = models.langs().into_iter().map(|s| s.to_string()).collect();
        eprintln!("[tinyasr] pack {} langs={:?}", path.display(), langs);
        packs.push(Pack { models, langs });
    }
    assert!(!packs.is_empty(), "no .tzf packs in models/");

    let mut lid_model = lid::Model::from_file("models/tinylid.bin").expect("tinylid.bin");
    if let Ok(vad) = std::fs::read("models/silero_vad.onnx") {
        let _ = lid_model.set_vad(&vad);
    }
    let server = Arc::new(Server { packs, lid: lid_model });

    let listener = TcpListener::bind(("0.0.0.0", port)).unwrap_or_else(|e| panic!("bind :{port}: {e}"));
    eprintln!("[tinyasr] listening on :{port}, {} pack(s), tinylid ready", server.packs.len());

    for stream in listener.incoming() {
        match stream {
            Ok(stream) => {
                let server = Arc::clone(&server);
                std::thread::spawn(move || {
                    if let Err(e) = handle(stream, &server) {
                        eprintln!("[tinyasr] connection error: {e}");
                    }
                });
            }
            Err(e) => eprintln!("[tinyasr] accept: {e}"),
        }
    }
}

fn handle(mut stream: TcpStream, server: &Server) -> std::io::Result<()> {
    // Request line + headers.
    let mut buf = Vec::new();
    let mut byte = [0u8; 1];
    let header_end = loop {
        if stream.read(&mut byte)? != 1 {
            return Ok(());
        }
        buf.push(byte[0]);
        if buf.ends_with(b"\r\n\r\n") {
            break buf.len() - 4;
        }
        if buf.len() > 64 * 1024 {
            return Ok(());
        }
    };
    let head = String::from_utf8_lossy(&buf[..header_end]).into_owned();
    let mut lines = head.lines();
    let mut request_line = lines.next().unwrap_or("").split_whitespace();
    let method = request_line.next().unwrap_or("").to_string();
    let path = request_line.next().unwrap_or("/").to_string();
    let mut content_type = String::new();
    let mut content_length = 0usize;
    for line in lines {
        let Some((k, v)) = line.split_once(':') else { continue };
        let k = k.trim().to_ascii_lowercase();
        let v = v.trim();
        if k == "content-type" {
            content_type = v.to_string();
        } else if k == "content-length" {
            content_length = v.parse().unwrap_or(0);
        }
    }

    let mut body = vec![0u8; content_length];
    stream.read_exact(&mut body)?;

    if method == "GET" && (path == "/health" || path == "/") {
        let json = if path == "/health" {
            r#"{"ok":true}"#.to_string()
        } else {
            let packs: Vec<String> = server
                .packs
                .iter()
                .map(|p| format!("{{\"langs\":{:?}}}", p.langs))
                .collect();
            format!(
                "{{\"service\":\"tinyasr\",\"version\":{},\"packs\":[{}]}}",
                tinyasr::version(),
                packs.join(",")
            )
        };
        return respond(&mut stream, "200 OK", json.as_bytes());
    }

    if method != "POST" || !path.starts_with("/v1/audio/transcriptions") {
        return respond(&mut stream, "404 Not Found", br#"{"error":"not found"}"#);
    }

    let boundary = content_type
        .split(';')
        .skip(1)
        .map(|s| s.trim())
        .find_map(|s| s.strip_prefix("boundary="))
        .map(|s| s.trim_matches('"').to_string());
    let Some(boundary) = boundary else {
        return respond(&mut stream, "400 Bad Request", br#"{"error":"missing multipart boundary"}"#);
    };

    let parts = parse_multipart(&body, &boundary);
    let Some((_, file)) = parts.iter().find(|(name, _)| name == "file") else {
        return respond(&mut stream, "400 Bad Request", br#"{"error":"no file part"}"#);
    };

    let Some(pcm) = wav_to_f32(file) else {
        // Not a 16 kHz mono WAV (e.g. a raw ogg voice note): solana's transcribe_any
        // falls back to ffmpeg and retries, so a clean error is the right answer.
        return respond(
            &mut stream,
            "415 Unsupported Media Type",
            br#"{"error":"expected 16 kHz mono WAV"}"#,
        );
    };
    let duration = pcm.len() as f64 / 16000.0;

    let candidates: Vec<&str> = server.packs.iter().flat_map(|p| p.langs.iter().map(|s| s.as_str())).collect();
    let lang = server.lid.detect(&pcm, &candidates);
    let Some((lang, prob)) = lang else {
        return respond(
            &mut stream,
            "200 OK",
            format!("{{\"text\":\"\",\"language\":null,\"duration\":{duration:.2}}}").as_bytes(),
        );
    };
    let Some(pack) = server.packs.iter().find(|p| p.langs.iter().any(|l| *l == lang)) else {
        return respond(
            &mut stream,
            "422 Unprocessable Entity",
            format!("{{\"error\":\"no pack serves {lang}\"}}").as_bytes(),
        );
    };

    let t0 = Instant::now();
    let mut t = match Transcription::new(&pack.models, &lang, 4) {
        Ok(t) => t,
        Err(e) => {
            return respond(
                &mut stream,
                "500 Internal Server Error",
                format!("{{\"error\":\"{e}\"}}").as_bytes(),
            )
        }
    };
    for c in pcm.chunks(16000) {
        t.push(c);
    }
    t.finish();
    let mut text = String::new();
    for words in &mut t {
        for w in words {
            if !w.join {
                text.push(' ');
            }
            text.push_str(&w.text);
        }
    }
    let elapsed = t0.elapsed().as_secs_f64();
    eprintln!(
        "[tinyasr] lang={lang} (p={prob:.2}) audio={duration:.1}s took={:.2}s ({:.0}x rt)",
        elapsed,
        duration / elapsed.max(1e-9)
    );

    let json = format!(
        "{{\"text\":\"{}\",\"language\":\"{lang}\",\"duration\":{duration:.2}}}",
        escape_json(text.trim())
    );
    respond(&mut stream, "200 OK", json.as_bytes())
}

fn respond(stream: &mut TcpStream, status: &str, body: &[u8]) -> std::io::Result<()> {
    write!(
        stream,
        "HTTP/1.1 {status}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
        body.len()
    )?;
    stream.write_all(body)?;
    stream.flush()
}

/// (name, data) for every multipart part.
fn parse_multipart(body: &[u8], boundary: &str) -> Vec<(String, Vec<u8>)> {
    let delim = format!("--{boundary}");
    let mut out = Vec::new();
    let mut pos = 0;
    while let Some(rel) = find_slice(&body[pos..], delim.as_bytes()) {
        let start = pos + rel + delim.len();
        if body.get(start..start + 2) == Some(b"--") {
            break;
        }
        let mut p = start;
        if body[p..].starts_with(b"\r\n") {
            p += 2;
        }
        let hdr_end = match find_slice(&body[p..], b"\r\n\r\n") {
            Some(i) => p + i,
            None => break,
        };
        let headers = String::from_utf8_lossy(&body[p..hdr_end]).into_owned();
        p = hdr_end + 4;
        let (data, next) = match find_slice(&body[p..], delim.as_bytes()) {
            Some(i) => {
                let mut e = p + i;
                if e >= 2 && body[e - 2] == b'\r' && body[e - 1] == b'\n' {
                    e -= 2;
                }
                (&body[p..e][..], p + i)
            }
            None => (&body[p..][..], body.len()),
        };
        let mut name = String::new();
        for line in headers.lines() {
            if line.to_ascii_lowercase().starts_with("content-disposition:") {
                for kv in line.split(';').skip(1) {
                    let kv = kv.trim();
                    if let Some(v) = kv.strip_prefix("name=") {
                        name = v.trim_matches('"').to_string();
                    }
                }
            }
        }
        out.push((name, data.to_vec()));
        pos = next;
    }
    out
}

fn find_slice(hay: &[u8], needle: &[u8]) -> Option<usize> {
    if needle.is_empty() || hay.len() < needle.len() {
        return None;
    }
    (0..=hay.len() - needle.len()).find(|&i| &hay[i..i + needle.len()] == needle)
}

/// 16 kHz mono WAV (any PCM width) -> f32 in [-1, 1]; None when not such a WAV.
fn wav_to_f32(data: &[u8]) -> Option<Vec<f32>> {
    if data.len() < 44 || &data[0..4] != b"RIFF" || &data[8..12] != b"WAVE" {
        return None;
    }
    let mut i = 12usize;
    let mut bits = 16u16;
    let mut channels = 1u16;
    let mut rate = 16000u32;
    let mut pcm: Vec<f32> = Vec::new();
    while i + 8 <= data.len() {
        let id = &data[i..i + 4];
        let len = u32::from_le_bytes(data[i + 4..i + 8].try_into().ok()?) as usize;
        if i + 8 + len > data.len() {
            return None;
        }
        let body = &data[i + 8..i + 8 + len];
        if id == b"fmt " && body.len() >= 16 {
            channels = u16::from_le_bytes([body[2], body[3]]);
            rate = u32::from_le_bytes([body[4], body[5], body[6], body[7]]);
            bits = u16::from_le_bytes([body[14], body[15]]);
        } else if id == b"data" {
            let samples: Vec<f32> = match bits {
                16 => body
                    .chunks_exact(2)
                    .map(|c| i16::from_le_bytes([c[0], c[1]]) as f32 / 32768.0)
                    .collect(),
                32 => body
                    .chunks_exact(4)
                    .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]) / 2147483648.0)
                    .collect(),
                8 => body.iter().map(|&b| (b as f32 - 128.0) / 128.0).collect(),
                _ => return None,
            };
            pcm = if channels > 1 {
                let mut out = Vec::with_capacity(samples.len() / channels as usize);
                for c in samples.chunks(channels as usize) {
                    out.push(c.iter().sum::<f32>() / channels as f32);
                }
                out
            } else {
                samples
            };
        }
        i += 8 + len + (len & 1);
    }
    if rate != 16000 || pcm.is_empty() {
        return None;
    }
    Some(pcm)
}

fn escape_json(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for c in s.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
            c => out.push(c),
        }
    }
    out
}