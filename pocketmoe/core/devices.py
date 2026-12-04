"""Device profiles.

The two numbers that decide everything on device are *flash read bandwidth* and
*sustained effective compute*. Both are deliberately conservative: a phone NPU
advertises hundreds of TOPS, but irregular MoE routing keeps utilisation low, so
the profile stores an effective GFLOP/s instead of a marketing number.

The default phone profile is calibrated against the two published anchors of
MiniCPM5-15B-A2.5B: 52 tok/s with unrestricted memory, 30 tok/s at ~3 GiB RSS.
``python -m pocketmoe calibrate`` prints how far the model lands on each.
"""
from dataclasses import dataclass

from .units import GB


@dataclass(frozen=True)
class DeviceProfile:
    name: str
    rss_budget: int           # bytes available to the process
    flash_bw: float           # bytes/s, sustained sequential read
    compute_flops: float      # effective FLOP/s for dense matmul during decode
    dram_bw: float            # bytes/s
    npu_tops: float           # advertised, informational only
    kind: str = "phone"
    notes: str = ""

    def describe(self):
        return {
            "name": self.name,
            "kind": self.kind,
            "rss_budget_gib": round(self.rss_budget / GB, 2),
            "flash_gbps": round(self.flash_bw / 1e9, 2),
            "effective_gflops": round(self.compute_flops / 1e9, 1),
            "dram_gbps": round(self.dram_bw / 1e9, 1),
            "npu_tops": self.npu_tops,
            "notes": self.notes,
        }


PROFILES = {
    # calibrated to 52 tok/s unrestricted and 30 tok/s at 3 GiB
    "iphone18promax": DeviceProfile(
        "iphone18promax", rss_budget=int(3.0 * GB), flash_bw=3.4e9,
        compute_flops=240e9, dram_bw=9.0e10, npu_tops=38.0, kind="phone",
        notes="published anchors: 52 tok/s unlimited, 30 tok/s at ~3 GiB"),
    "iphone16pro": DeviceProfile(
        "iphone16pro", rss_budget=int(2.4 * GB), flash_bw=2.6e9,
        compute_flops=170e9, dram_bw=7.2e10, npu_tops=35.0, kind="phone"),
    "pixel10pro": DeviceProfile(
        "pixel10pro", rss_budget=int(3.5 * GB), flash_bw=2.9e9,
        compute_flops=150e9, dram_bw=6.8e10, npu_tops=45.0, kind="phone"),
    "snapdragon_x2_elite": DeviceProfile(
        "snapdragon_x2_elite", rss_budget=int(6.0 * GB), flash_bw=4.2e9,
        compute_flops=260e9, dram_bw=1.35e11, npu_tops=80.0, kind="phone"),
    "m4_air_16gb": DeviceProfile(
        "m4_air_16gb", rss_budget=int(11.0 * GB), flash_bw=5.0e9,
        compute_flops=1.4e12, dram_bw=1.2e11, npu_tops=38.0, kind="laptop",
        notes="unified memory; no per-token weight streaming needed"),
    "ryzen_ai_395": DeviceProfile(
        "ryzen_ai_395", rss_budget=int(20.0 * GB), flash_bw=6.0e9,
        compute_flops=1.9e12, dram_bw=2.56e11, npu_tops=50.0, kind="laptop"),
    "rk3588": DeviceProfile(
        "rk3588", rss_budget=int(4.0 * GB), flash_bw=0.9e9,
        compute_flops=24e9, dram_bw=2.4e10, npu_tops=6.0, kind="sbc",
        notes="cheap board; bandwidth starved, see docs/09-device-envelope.md"),
    "jetson_orin_nano": DeviceProfile(
        "jetson_orin_nano", rss_budget=int(7.0 * GB), flash_bw=1.2e9,
        compute_flops=60e9, dram_bw=6.8e10, npu_tops=67.0, kind="edge"),
    "x86_laptop_q4": DeviceProfile(
        "x86_laptop_q4", rss_budget=int(8.0 * GB), flash_bw=2.0e9,
        compute_flops=3.0e11, dram_bw=5.12e10, npu_tops=0.0, kind="laptop",
        notes="AVX-512, no NPU; compute is the constraint, not flash"),
    "raspberry_pi_5": DeviceProfile(
        "raspberry_pi_5", rss_budget=int(3.0 * GB), flash_bw=0.4e9,
        compute_flops=8e9, dram_bw=1.7e10, npu_tops=0.0, kind="sbc"),
    "server_h100": DeviceProfile(
        "server_h100", rss_budget=int(700.0 * GB), flash_bw=7.0e9,
        compute_flops=9.0e14, dram_bw=3.35e12, npu_tops=0.0, kind="server",
        notes="reference point for the same spec at full precision"),
}


def get(name):
    if isinstance(name, DeviceProfile):
        return name
    if name not in PROFILES:
        raise KeyError("unknown device %r (have: %s)" % (name, ", ".join(sorted(PROFILES))))
    return PROFILES[name]


def listing():
    return [PROFILES[k].describe() for k in sorted(PROFILES)]


def with_rss(device, rss_bytes):
    """Same device, different memory cap - how the unlimited anchor is modelled."""
    return DeviceProfile(device.name + "@cap", int(rss_bytes), device.flash_bw,
                         device.compute_flops, device.dram_bw, device.npu_tops,
                         device.kind, device.notes)


def unlimited(device):
    return with_rss(device, int(1024 * GB))
