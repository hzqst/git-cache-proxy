// SPDX-License-Identifier: Apache-2.0
//! One writer per oid. Each reader has its own file offset and waits only
//! when it reaches the published prefix, so slow clients never stall a fill.

use std::collections::HashMap;
use std::io;
use std::path::{Path, PathBuf};
use std::pin::Pin;
use std::sync::{Arc, Mutex};
use std::task::{Context, Poll, ready};

use anyhow::{Context as _, Result, anyhow, bail};
use ring::rand::{SecureRandom, SystemRandom};
use tokio::fs::{self, File};
use tokio::io::{AsyncRead, AsyncReadExt, ReadBuf, Take};
use tokio::sync::watch;

use super::INCOMING_DIR;
use crate::repo;

#[derive(Clone, Copy)]
pub(super) enum Progress {
    Pending,
    Writing(u64),
    Complete,
    Failed,
}

/// Register before waiting for capacity so concurrent readers of the same
/// object can join even when the last download permit has just been taken.
#[derive(Clone, Default)]
pub(super) struct Flights(Arc<Mutex<HashMap<String, Flight>>>);

pub(super) struct Slot {
    flights: Flights,
    oid: String,
}

impl Drop for Slot {
    fn drop(&mut self) {
        self.flights
            .0
            .lock()
            .expect("lfs slots lock")
            .remove(&self.oid);
    }
}

type Owner = (Slot, watch::Sender<Progress>);

impl Flights {
    pub fn register(
        &self,
        root: &Path,
        oid: &str,
        size: Option<u64>,
    ) -> Result<(Flight, Option<Owner>)> {
        let mut slots = self.0.lock().expect("lfs slots lock");
        if let Some(flight) = slots.get(oid) {
            if size.is_some_and(|n| n != flight.size) {
                bail!("inconsistent size for in-flight lfs object");
            }
            return Ok((flight.clone(), None));
        }
        let size = size.context("cache miss without an object size")?;
        let (flight, tx) = Flight::new(root, size)?;
        slots.insert(oid.to_owned(), flight.clone());
        let slot = Slot {
            flights: self.clone(),
            oid: oid.to_owned(),
        };
        Ok((flight, Some((slot, tx))))
    }
}

#[derive(Clone)]
pub(super) struct Flight {
    pub size: u64,
    pub tmp: PathBuf,
    progress: watch::Receiver<Progress>,
}

impl Flight {
    fn new(root: &Path, size: u64) -> Result<(Self, watch::Sender<Progress>)> {
        // A container restart can reuse the same pid and counter.
        let mut nonce = [0; 16];
        SystemRandom::new()
            .fill(&mut nonce)
            .map_err(|_| anyhow!("generate lfs temp name"))?;
        let tmp = root
            .join(repo::LFS_OBJECTS_DIR)
            .join(INCOMING_DIR)
            .join(format!("{:032x}", u128::from_le_bytes(nonce)));
        let (tx, progress) = watch::channel(Progress::Pending);
        Ok((
            Self {
                size,
                tmp,
                progress,
            },
            tx,
        ))
    }

    pub async fn wait_until_cached(&mut self) -> io::Result<()> {
        wait(&mut self.progress, self.size, self.size).await?;
        Ok(())
    }

    pub async fn follow(mut self, path: &Path) -> io::Result<Follower> {
        let available = wait(&mut self.progress, 0, self.size).await?;
        if available == self.size {
            return Follower::cached(path).await;
        }
        let file = match File::open(&self.tmp).await {
            Ok(file) => file,
            // The writer may have renamed the file since the notification.
            Err(e) if e.kind() == io::ErrorKind::NotFound => {
                self.wait_until_cached().await?;
                return Follower::cached(path).await;
            }
            Err(e) => return Err(e),
        };
        Ok(Follower {
            size: self.size,
            available,
            file: file.take(available),
            progress: Some(self.progress),
            waiting: None,
        })
    }
}

async fn wait(rx: &mut watch::Receiver<Progress>, offset: u64, size: u64) -> io::Result<u64> {
    let state = *rx
        .wait_for(|state| match state {
            Progress::Pending => false,
            Progress::Writing(n) => *n > offset,
            Progress::Complete | Progress::Failed => true,
        })
        .await
        .map_err(|_| io::Error::other("lfs download stopped"))?;
    match state {
        Progress::Writing(n) => Ok(n),
        Progress::Complete => Ok(size),
        _ => Err(io::Error::other("lfs download failed")),
    }
}

type Wait = Pin<Box<dyn Future<Output = io::Result<u64>> + Send>>;

pub(crate) struct Follower {
    pub size: u64,
    available: u64,
    file: Take<File>,
    progress: Option<watch::Receiver<Progress>>,
    waiting: Option<Wait>,
}

impl Follower {
    pub(super) async fn cached(path: &Path) -> io::Result<Self> {
        let file = File::open(path).await?;
        let size = file.metadata().await?.len();
        Ok(Self {
            size,
            available: size,
            file: file.take(size),
            progress: None,
            waiting: None,
        })
    }
}

impl AsyncRead for Follower {
    fn poll_read(
        mut self: Pin<&mut Self>,
        cx: &mut Context<'_>,
        buf: &mut ReadBuf<'_>,
    ) -> Poll<io::Result<()>> {
        if buf.remaining() == 0 {
            return Poll::Ready(Ok(()));
        }
        if self.file.limit() == 0 {
            if self.available == self.size {
                return Poll::Ready(Ok(()));
            }
            let offset = self.available;
            let size = self.size;
            if self.waiting.is_none() {
                let mut rx = self.progress.as_ref().expect("in-flight object").clone();
                self.waiting = Some(Box::pin(async move { wait(&mut rx, offset, size).await }));
            }
            let n = ready!(self.waiting.as_mut().unwrap().as_mut().poll(cx))?;
            self.waiting = None;
            self.available = n;
            self.file.set_limit(n - offset);
        }
        let before = buf.filled().len();
        ready!(Pin::new(&mut self.file).poll_read(cx, buf))?;
        if buf.filled().len() == before {
            return Poll::Ready(Err(io::ErrorKind::UnexpectedEof.into()));
        }
        Poll::Ready(Ok(()))
    }
}

/// Own only files this fill created. Cancellation skips async error handlers.
pub(super) struct TempFile<'a>(Option<&'a Path>);

impl<'a> TempFile<'a> {
    pub async fn create(path: &'a Path) -> io::Result<(Self, File)> {
        fs::create_dir_all(path.parent().expect("incoming dir")).await?;
        let file = File::create_new(path).await?;
        Ok((Self(Some(path)), file))
    }

    pub async fn commit(mut self, path: &Path) -> io::Result<()> {
        fs::create_dir_all(path.parent().expect("lfs shard dir")).await?;
        fs::rename(self.0.expect("owned temporary file"), path).await?;
        self.0 = None;
        Ok(())
    }
}

impl Drop for TempFile<'_> {
    fn drop(&mut self) {
        if let Some(path) = self.0
            && let Err(e) = std::fs::remove_file(path)
        {
            tracing::warn!(error = %e, "remove incomplete lfs object failed");
        }
    }
}
