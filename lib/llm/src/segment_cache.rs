// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Optional process-local LRU and shared, direct-mapped cache for Fastokens.
//! Keep the normal prefix cache on ordinary misses. The pinned Fastokens
//! backend encodes each renderer segment independently without post-processing.
use crate::tokenizers::{
    CacheTokenUsage, CacheTokenUsageFn, EncodeSegment, Encoding,
    traits::{DecodeResult, Decoder, Encoder, Tokenizer},
};
use anyhow::{Context, Result, ensure};
use lru::LruCache;
use std::fs::{File, OpenOptions};
use std::os::unix::fs::{FileExt, MetadataExt, OpenOptionsExt};
use std::path::Path;
use std::sync::{Arc, Mutex, OnceLock};

type Key = [u8; 32];
const SLOT: usize = 256 * 1024;
const HEADER: usize = 32 + 4 + 32;
const MAX_IDS: usize = (SLOT - HEADER) / 4;
struct Local {
    bytes: usize,
    entries: LruCache<Key, Arc<[u32]>>,
}
struct Pool {
    file: File,
    slots: u64,
    local: Mutex<Local>,
    capacity: usize,
}

impl Pool {
    fn open(dir: &Path, bytes: u64, capacity: usize) -> Result<Self> {
        ensure!(
            bytes >= SLOT as u64 && bytes.is_multiple_of(SLOT as u64) && bytes <= i64::MAX as u64,
            "invalid shared tokenizer cache size"
        );
        let dir_meta = dir.metadata()?;
        ensure!(
            dir_meta.is_dir() && dir_meta.mode() & 0o022 == 0,
            "cache directory must not be group/world writable"
        );
        let file = OpenOptions::new()
            .read(true)
            .write(true)
            .create(true)
            .truncate(false)
            .mode(0o600)
            .custom_flags(libc::O_NOFOLLOW | libc::O_NONBLOCK)
            .open(dir.join(format!("fastokens-032-v2-{bytes}.pool")))?;
        let meta = file.metadata()?;
        ensure!(
            meta.is_file() && meta.nlink() == 1 && meta.mode() & 0o077 == 0,
            "unsafe shared tokenizer cache file"
        );
        if meta.len() == 0 {
            file.set_len(bytes)?;
        } else {
            ensure!(meta.len() == bytes, "unexpected pool length");
        }
        Ok(Self {
            file,
            slots: bytes / (SLOT as u64),
            local: Mutex::new(Local {
                bytes: 0,
                entries: LruCache::unbounded(),
            }),
            capacity,
        })
    }
    fn offset(&self, key: &Key) -> u64 {
        u64::from_le_bytes(key[..8].try_into().unwrap()) % self.slots * SLOT as u64
    }
    fn remember(&self, key: Key, ids: Arc<[u32]>) {
        // Include a conservative allowance for the LRU node, key and Arc.
        let charge = |n: usize| n * 4 + 160;
        let size = charge(ids.len());
        if size > self.capacity {
            return;
        }
        let Ok(mut local) = self.local.lock() else {
            return;
        };
        if let Some(old) = local.entries.put(key, ids) {
            local.bytes -= charge(old.len());
        }
        local.bytes += size;
        while local.bytes > self.capacity {
            let Some((_, old)) = local.entries.pop_lru() else {
                break;
            };
            local.bytes -= charge(old.len());
        }
    }
    fn read(&self, key: &Key) -> Option<Arc<[u32]>> {
        if let Some(hit) = self.local.lock().ok()?.entries.get(key).cloned() {
            return Some(hit);
        }
        let offset = self.offset(key);
        let mut header = [0u8; HEADER];
        self.file.read_exact_at(&mut header, offset).ok()?;
        if &header[..32] != key {
            return None;
        }
        let n = u32::from_le_bytes(header[32..36].try_into().ok()?) as usize;
        if !(1..=MAX_IDS).contains(&n) {
            return None;
        }
        let mut data = vec![0u8; 4 * n];
        self.file
            .read_exact_at(&mut data, offset + HEADER as u64)
            .ok()?;
        // A concurrent writer may have replaced this direct-mapped slot.
        if blake3::keyed_hash(key, &data).as_bytes()[..] != header[36..] {
            return None;
        }
        let ids: Arc<[u32]> = data
            .chunks_exact(4)
            .map(|chunk| u32::from_le_bytes(chunk.try_into().unwrap()))
            .collect();
        self.remember(*key, ids.clone());
        Some(ids)
    }
    fn write(&self, key: Key, ids: &[u32]) {
        if !(1..=MAX_IDS).contains(&ids.len()) {
            return;
        }
        self.remember(key, ids.into());
        let mut record = Vec::with_capacity(HEADER + 4 * ids.len());
        record.extend_from_slice(&key);
        record.extend_from_slice(&(ids.len() as u32).to_le_bytes());
        record.resize(HEADER, 0);
        for id in ids {
            record.extend_from_slice(&id.to_le_bytes());
        }
        let digest = blake3::keyed_hash(&key, &record[HEADER..]);
        record[36..HEADER].copy_from_slice(digest.as_bytes());
        if let Err(error) = self.file.write_all_at(&record, self.offset(&key)) {
            tracing::debug!(%error,"shared tokenizer cache write bypassed");
        }
    }
}

struct Tiered {
    pool: Arc<Pool>,
    namespace: Key,
    inner: Arc<dyn Tokenizer>,
    observe: CacheTokenUsageFn,
}

pub(crate) fn wrap(
    inner: Arc<dyn Tokenizer>,
    path: &Path,
    observe: CacheTokenUsageFn,
) -> Arc<dyn Tokenizer> {
    static POOL: OnceLock<Option<Arc<Pool>>> = OnceLock::new();
    let Some(dir) = std::env::var_os("DYN_TOKENIZER_SHARED_DIR") else {
        return inner;
    };
    let pool = POOL.get_or_init(|| {
        let open = || -> Result<Pool> {
            let shared = std::env::var("DYN_TOKENIZER_SHARED_BYTES")
                .context("set DYN_TOKENIZER_SHARED_BYTES")?
                .parse()?;
            let private = std::env::var("DYN_TOKENIZER_LOCAL_BYTES")
                .unwrap_or_else(|_| "67108864".to_owned())
                .parse()?;
            Pool::open(Path::new(&dir), shared, private)
        };
        match open() {
            Ok(p) => {
                tracing::info!(
                    slots = p.slots,
                    local_bytes = p.capacity,
                    "shared tokenizer cache active"
                );
                Some(Arc::new(p))
            }
            Err(error) => {
                tracing::warn!(%error,"using original tokenizer cache");
                None
            }
        }
    });
    let Some(pool) = pool else { return inner };
    let get_namespace = || -> Result<Key> {
        let bytes = std::fs::read(path)?;
        let config: serde_json::Value = serde_json::from_slice(&bytes)?;
        let dropout = &config["model"]["dropout"];
        ensure!(
            config["model"]["type"] == "BPE"
                && (dropout.is_null() || dropout.as_f64() == Some(0.0))
                && config["padding"].is_null()
                && config["truncation"].is_null(),
            "unsupported tokenizer settings"
        );
        Ok(*blake3::hash(&bytes).as_bytes())
    };
    match get_namespace() {
        Ok(namespace) => Arc::new(Tiered {
            pool: pool.clone(),
            namespace,
            inner,
            observe,
        }),
        Err(error) => {
            tracing::warn!(%error,"segment cache bypassed");
            inner
        }
    }
}

impl Tiered {
    fn lookup(
        &self,
        text: &str,
        mode: u8,
        encode: impl FnOnce() -> Result<Encoding>,
    ) -> Result<Encoding> {
        if !(64..=4 * 1024 * 1024).contains(&text.len()) {
            return encode();
        }
        let mut hasher = blake3::Hasher::new_keyed(&self.namespace);
        hasher.update(&[mode]);
        hasher.update(text.as_bytes());
        let key = *hasher.finalize().as_bytes();
        if let Some(ids) = self.pool.read(&key) {
            (self.observe)(CacheTokenUsage {
                cached_tokens: ids.len() as _,
                uncached_tokens: 0,
            });
            dynamo_runtime::metrics::frontend_perf::TOKENIZER_CACHE_HITS_TOTAL.inc();
            return Ok(Encoding::Sp(ids.to_vec()));
        }
        // The existing instrumented prefix cache accounts for misses and partial hits.
        let encoding = encode()?;
        self.pool.write(key, encoding.token_ids());
        Ok(encoding)
    }
}
impl Encoder for Tiered {
    fn encode(&self, text: &str) -> Result<Encoding> {
        self.lookup(text, 0, || self.inner.encode(text))
    }
    fn encode_batch(&self, inputs: &[&str]) -> Result<Vec<Encoding>> {
        inputs.iter().map(|s| self.encode(s)).collect()
    }
    fn encode_segments(&self, segments: &[EncodeSegment<'_>]) -> Result<Encoding> {
        let mut ids = Vec::new();
        for seg in segments {
            let enc = self.lookup(seg.text, 1 + u8::from(seg.allow_special), || {
                self.inner.encode_segments(std::slice::from_ref(seg))
            })?;
            ids.extend_from_slice(enc.token_ids());
        }
        Ok(Encoding::Sp(ids))
    }
}
impl Decoder for Tiered {
    fn decode(&self, t: &[u32], skip: bool) -> Result<DecodeResult> {
        self.inner.decode(t, skip)
    }
}
impl Tokenizer for Tiered {
    fn validate_prefix_cache(&self) -> Result<()> {
        self.inner.validate_prefix_cache()
    }
    fn vocab_size(&self) -> Option<usize> {
        self.inner.vocab_size()
    }
    fn token_to_id(&self, t: &str) -> Result<Option<u32>> {
        self.inner.token_to_id(t)
    }
    fn special_token_ids(&self) -> Result<Vec<u32>> {
        self.inner.special_token_ids()
    }
    fn num_special_tokens_added(&self) -> Result<usize> {
        self.inner.num_special_tokens_added()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tokenizers::FastTokenizer;
    use std::sync::atomic::{AtomicUsize, Ordering};

    #[test]
    fn shared_slot_rejects_corruption_and_eviction() {
        let dir = tempfile::tempdir().unwrap();
        let open = || Pool::open(dir.path(), SLOT as u64, 0).unwrap();
        let a = open();
        let b = open();
        a.write([1; 32], &[1, 2, 3]);
        assert_eq!(&*b.read(&[1; 32]).unwrap(), &[1, 2, 3]);
        a.file.write_all_at(&[200], HEADER as u64).unwrap();
        assert!(b.read(&[1; 32]).is_none());
        a.write([2; 32], &[99]);
        assert!(b.read(&[1; 32]).is_none());
        assert_eq!(&*b.read(&[2; 32]).unwrap(), &[99]);
        assert!(Pool::open(dir.path(), 1, 0).is_err());
    }

    #[test]
    fn independent_readers_preserve_token_ids_and_control_boundaries() {
        let dir = tempfile::tempdir().unwrap();
        let inner = Arc::new(
            FastTokenizer::from_file(concat!(
                env!("CARGO_MANIFEST_DIR"),
                "/tests/data/sample-models/TinyLlama_v1.1/tokenizer.json"
            ))
            .unwrap(),
        );
        let hits = Arc::new(AtomicUsize::new(0));
        let reader = |namespace| {
            let hits = hits.clone();
            Tiered {
                pool: Arc::new(Pool::open(dir.path(), 256 * SLOT as u64, 1024 * 1024).unwrap()),
                inner: inner.clone(),
                namespace,
                observe: Arc::new(move |usage| {
                    hits.fetch_add(usage.cached_tokens as usize, Ordering::Relaxed);
                }),
            }
        };
        let text = "<s>选择正确的答案: hello world 12345</s>".repeat(12);
        let segments = [
            EncodeSegment::ordinary(&text),
            EncodeSegment::control(&text),
        ];
        let expected = inner.encode_segments(&segments).unwrap();
        let producer = reader([1; 32]);
        assert_eq!(
            producer.encode_segments(&segments).unwrap().token_ids(),
            expected.token_ids()
        );
        assert_eq!(hits.load(Ordering::Relaxed), 0);
        let consumer = reader([1; 32]);
        assert_eq!(
            consumer.encode_segments(&segments).unwrap().token_ids(),
            expected.token_ids()
        );
        assert_eq!(hits.load(Ordering::Relaxed), expected.token_ids().len());
        let other = reader([2; 32]);
        assert_eq!(
            other.encode_segments(&segments).unwrap().token_ids(),
            expected.token_ids()
        );
        assert_eq!(
            other.encode(&text).unwrap().token_ids(),
            inner.encode(&text).unwrap().token_ids()
        );
        assert_eq!(hits.load(Ordering::Relaxed), expected.token_ids().len());
    }
}
