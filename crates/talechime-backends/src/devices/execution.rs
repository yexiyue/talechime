//! Transfer a frozen choice to the owner thread, never a live inference object.
use talechime_core::backend::BackendError;
use talechime_protocol::Device;

pub(crate) struct Execution {
    pub(crate) device: Device,
    #[cfg(any(
        feature = "qwen-rocm",
        feature = "voxcpm-rocm",
        feature = "omnivoice-rocm"
    ))]
    rocm: Option<String>,
    #[cfg(feature = "voxcpm-vulkan")]
    pub(crate) calibrating: bool,
    #[cfg(any(
        feature = "qwen-vulkan",
        feature = "voxcpm-vulkan",
        feature = "omnivoice-vulkan"
    ))]
    session: Option<vulkan::Session>,
}

impl Execution {
    pub(crate) fn capture(device: Device) -> Result<Self, BackendError> {
        Ok(Self {
            device,
            #[cfg(any(
                feature = "qwen-rocm",
                feature = "voxcpm-rocm",
                feature = "omnivoice-rocm"
            ))]
            rocm: if device == Device::Rocm {
                let gpu =
                    super::rocm::open().map_err(|e| BackendError::Initialize(e.to_string()))?;
                Some(
                    gpu.as_rocm_device()
                        .map_err(|e| BackendError::Initialize(e.to_string()))?
                        .cache_identity()
                        .map_err(|e| BackendError::Initialize(e.to_string()))?,
                )
            } else {
                None
            },
            #[cfg(feature = "voxcpm-vulkan")]
            calibrating: vulkan::CALIBRATION.try_with(|_| ()).is_ok(),
            #[cfg(any(
                feature = "qwen-vulkan",
                feature = "voxcpm-vulkan",
                feature = "omnivoice-vulkan"
            ))]
            session: (device == Device::Vulkan)
                .then(vulkan::Session::capture)
                .transpose()
                .map_err(|e| BackendError::Initialize(e.to_string()))?,
        })
    }

    pub(crate) fn identity(&self) -> Option<String> {
        #[cfg(any(
            feature = "qwen-rocm",
            feature = "voxcpm-rocm",
            feature = "omnivoice-rocm"
        ))]
        if let Some(id) = &self.rocm {
            return Some(id.clone());
        }
        #[cfg(any(
            feature = "qwen-vulkan",
            feature = "voxcpm-vulkan",
            feature = "omnivoice-vulkan"
        ))]
        if let Some(session) = &self.session {
            return Some(session.identity());
        }
        None
    }

    pub(crate) fn cache_identity(&self, base: String) -> String {
        match self.identity() {
            Some(plan) => format!("{base}:{plan}"),
            None => base,
        }
    }

    pub(crate) fn initialize<T>(&self, build: impl FnOnce() -> T) -> T {
        #[cfg(any(
            feature = "qwen-vulkan",
            feature = "voxcpm-vulkan",
            feature = "omnivoice-vulkan"
        ))]
        let _guard = self.session.as_ref().map(|session| session.plan.enter());
        build()
    }
}

#[cfg(any(
    feature = "qwen-vulkan",
    feature = "voxcpm-vulkan",
    feature = "omnivoice-vulkan"
))]
pub(crate) mod vulkan {
    use anyhow::{Result, ensure};
    use candle_core::{Device, vulkan_backend::tuning::Plan};
    use std::sync::{Arc, Mutex};

    // All three adapters currently open the same selected ordinal. Protect the
    // entire resident session, including initialization, cancellation and join.
    #[derive(Default)]
    struct Owners {
        readers: usize,
        calibrating: bool,
    }
    static OWNERS: Mutex<Owners> = Mutex::new(Owners {
        readers: 0,
        calibrating: false,
    });

    pub(crate) struct Lease(bool);
    impl Lease {
        pub(crate) fn acquire(exclusive: bool) -> Result<Arc<Self>> {
            let mut owners = OWNERS.lock().unwrap_or_else(|e| e.into_inner());
            ensure!(
                !owners.calibrating && (!exclusive || owners.readers == 0),
                "Vulkan device busy"
            );
            if exclusive {
                owners.calibrating = true;
            } else {
                owners.readers += 1;
            }
            Ok(Arc::new(Self(exclusive)))
        }
    }
    impl Drop for Lease {
        fn drop(&mut self) {
            let mut owners = OWNERS.lock().unwrap_or_else(|e| e.into_inner());
            if self.0 {
                owners.calibrating = false;
            } else {
                owners.readers -= 1;
            }
        }
    }

    tokio::task_local! {
        pub(crate) static SESSION: Session;
        pub(crate) static CALIBRATION: ();
    }

    #[derive(Clone)]
    pub(crate) struct Session {
        pub(crate) plan: Arc<Plan>,
        pub(crate) profile: String,
        pub(crate) _lease: Arc<Lease>,
    }
    impl Session {
        pub(super) fn capture() -> Result<Self> {
            if let Ok(session) = SESSION.try_with(Clone::clone) {
                return Ok(session);
            }
            let lease = Lease::acquire(false)?;
            let device = Device::new_vulkan(0)?;
            let profile = device
                .as_vulkan_device()?
                .profile_key()
                .unwrap_or_else(|| format!("ephemeral-{:?}", std::time::SystemTime::now()));
            Ok(Self {
                plan: Plan::baseline(),
                profile,
                _lease: lease,
            })
        }

        pub(super) fn identity(&self) -> String {
            talechime_protocol::text_hash(&format!("{}:{}", self.profile, self.plan.id()))
        }
    }
}

#[cfg(all(
    test,
    any(
        feature = "qwen-vulkan",
        feature = "voxcpm-vulkan",
        feature = "omnivoice-vulkan"
    )
))]
mod tests {
    use super::vulkan::{Lease, SESSION, Session};
    use super::*;
    use candle_core::vulkan_backend::tuning::Plan;
    use std::sync::Arc;

    #[tokio::test]
    async fn worker_keeps_its_own_policy_and_excludes_other_calibrations() {
        let lease = Lease::acquire(true).unwrap();
        let observer = Plan::observe();
        let session = Session {
            profile: "profile".into(),
            plan: observer.clone(),
            _lease: lease.clone(),
        };
        let frozen = SESSION
            .scope(session, async {
                tokio::task::yield_now().await;
                Execution::capture(Device::Vulkan).unwrap()
            })
            .await;
        drop(lease);
        assert!(Lease::acquire(false).is_err());
        assert!(Lease::acquire(true).is_err());
        assert!(Arc::ptr_eq(
            &frozen.session.as_ref().unwrap().plan,
            &observer
        ));
        assert!(SESSION.try_with(|_| ()).is_err());
        drop(frozen);
        let reader = Lease::acquire(false).unwrap();
        assert!(Lease::acquire(true).is_err());
        drop(reader);
        assert!(Lease::acquire(true).is_ok());
    }
}
