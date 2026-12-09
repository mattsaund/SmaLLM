//! Checks that SmaLLM decodes PNG and JPEG files to exactly the pixels
//! llama.cpp's `stb_image` makes of them, and that damaged files do no harm.
//!
//! The files in `tests/golden/images` are small crops of llama.cpp's test
//! image, written by ImageMagick and libjpeg-turbo in every kind the
//! decoders read: PNG of each color type and depth, with palettes,
//! transparency and interlacing, and JPEG baseline and progressive, with
//! each chroma sampling, restart markers, gray, RGB and CMYK.
//! `stbi.txt` holds the size of each and a hash of its pixels, from
//! `tools/reference/stbi.c`. `tools/reference/README.md` says how to write
//! them again.
//!
//! `stb_image` gets the last blocks of these progressive JPEGs wrong, by up
//! to 75 levels where libjpeg-turbo's `djpeg` and SmaLLM agree within 3, as
//! for any file. So each progressive file has a baseline twin with the same
//! frequencies, made by `jpegtran`, and decodes to its twin's pixels, which
//! are `stb_image`'s.

use smallm::image::{self, Image, Limits};

/// The folder of the files.
fn folder() -> String {
    format!("{}/tests/golden/images", env!("CARGO_MANIFEST_DIR"))
}

fn read(name: &str) -> Vec<u8> {
    let path = format!("{}/{name}", folder());
    std::fs::read(&path).unwrap_or_else(|error| panic!("{path}: {error}"))
}

/// FNV-1a over 64 bits, as `stbi.c` hashes the pixels.
fn fnv1a(bytes: &[u8]) -> u64 {
    let mut hash = 0xcbf2_9ce4_8422_2325u64;
    for &byte in bytes {
        hash = (hash ^ u64::from(byte)).wrapping_mul(0x0000_0100_0000_01b3);
    }
    hash
}

/// Each file `stb_image` decodes: its name, size and the hash of its pixels.
fn expected() -> Vec<(String, usize, usize, u64)> {
    let list = std::fs::read_to_string(format!("{}/stbi.txt", folder())).unwrap();
    list.lines()
        .filter_map(|line| {
            let fields: Vec<&str> = line.split_whitespace().collect();
            match fields[..] {
                [name, width, height, hash] => Some((
                    name.to_string(),
                    width.parse().ok()?,
                    height.parse().ok()?,
                    u64::from_str_radix(hash, 16).ok()?,
                )),
                _ => None,
            }
        })
        .collect()
}

#[test]
fn pixels_are_stb_images() {
    let expected = expected();
    assert!(expected.len() >= 30, "{}", expected.len());
    for (name, width, height, hash) in expected {
        // stb_image leaves the orientation alone, and gets progressive files
        // wrong.
        let progressive = name.contains("progressive") && !name.contains("_baseline");
        if name == "jturned.jpg" || progressive {
            continue;
        }
        let image = image::decode(&read(&name)).unwrap_or_else(|error| panic!("{name}: {error}"));
        assert_eq!((image.width(), image.height()), (width, height), "{name}");
        assert_eq!(fnv1a(image.pixels()), hash, "{name}");
    }
}

#[test]
fn progressive_files_decode_as_their_baseline_twins() {
    for name in ["jprogressive", "jprogressive444", "jgrayprogressive"] {
        let progressive = image::decode(&read(&format!("{name}.jpg"))).unwrap();
        let baseline = image::decode(&read(&format!("{name}_baseline.jpg"))).unwrap();
        assert_eq!(progressive, baseline, "{name}");
    }
}

#[test]
fn a_turned_photo_is_turned_upright() {
    // The same JPEG with an EXIF block that says it is a quarter turned.
    let upright = image::decode(&read("j420.jpg")).unwrap();
    let turned = image::decode(&read("jturned.jpg")).unwrap();
    assert_eq!((turned.width(), turned.height()), (29, 37));
    for y in 0..29 {
        for x in 0..37 {
            // The left column of the file is the top row of the photo.
            assert_eq!(turned.get(28 - y, x), upright.get(x, y), "{x} {y}");
        }
    }
}

#[test]
fn files_stb_image_fails_on() {
    // Progressive with restart markers: stb_image stops at the first, but
    // the frequencies are those of the same image without them.
    let with = image::decode(&read("jrestartprogressive.jpg")).unwrap();
    let without = image::decode(&read("jprogressive.jpg")).unwrap();
    assert_eq!(with, without);
    // Arithmetic coding is not read.
    assert!(image::decode(&read("jarithmetic.jpg")).is_err());
}

#[test]
fn damaged_files_do_no_harm() {
    // Every file cut short at many places, and with bytes changed, decodes
    // to something or fails, and never panics.
    let names: Vec<String> = std::fs::read_dir(folder())
        .unwrap()
        .filter_map(|entry| entry.ok()?.file_name().into_string().ok())
        .filter(|name| name.ends_with(".png") || name.ends_with(".jpg"))
        .collect();
    assert!(names.len() > 30);
    let mut seed = 0x2545_f491_4f6c_dd1du64;
    let mut random = move || {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        seed
    };
    for name in &names {
        let data = read(name);
        for cut in (0..data.len()).step_by(7) {
            let _ = image::decode(&data[..cut]);
        }
        for _ in 0..200 {
            let mut bad = data.clone();
            for _ in 0..1 + random() % 4 {
                let at = (random() % bad.len() as u64) as usize;
                bad[at] ^= 1 << (random() % 8);
            }
            if let Ok(image) = image::decode(&bad) {
                assert_eq!(image.pixels().len(), image.width() * image.height() * 3);
            }
        }
    }
}

#[test]
fn a_cut_jpeg_shows_what_it_has() {
    // Coded data that ends early reads as zeros, as stb_image reads it.
    let data = read("joptimized.jpg");
    let image = image::decode(&data[..data.len() * 2 / 3]).unwrap();
    assert_eq!((image.width(), image.height()), (131, 67));
    let whole = image::decode(&data).unwrap();
    assert_eq!(image.pixels()[..300], whole.pixels()[..300]);
}

#[test]
fn sizes_are_checked_before_pixels() {
    let small = Limits {
        pixels: 1000,
        side: 1000,
    };
    for name in [
        "j420.jpg",
        "prgb.png",
        "pinterlaced.png",
        "jprogressive.jpg",
    ] {
        assert!(image::decode_within(&read(name), &small).is_err(), "{name}");
    }
    // A PNG header that asks for four billion pixels fails at once.
    let mut huge = read("prgb.png");
    huge[16..24].copy_from_slice(&[0x00, 0x01, 0x00, 0x00, 0x00, 0x01, 0x00, 0x00]);
    assert!(image::decode(&huge).is_err());
    assert!(Image::new(2, 2, vec![0; 12]).is_ok());
}
