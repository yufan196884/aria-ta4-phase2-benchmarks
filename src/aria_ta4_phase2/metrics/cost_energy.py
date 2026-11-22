"""Cost (tasks/$, buy and rent) and estimated energy for a Run.

The hardware catalog and the agentic cost formulas are **ported** from TEASBench
at commit ``TEASBENCH_COMMIT`` (``postprocessing/moe_cost_metrics/hardware_catalog.py``
and ``postprocessing/agentic_cost_metrics/compute_agentic_cost.py``); nothing
imports TEASBench. Values TEASBench lacks are explicit placeholders (``None``
with a note), never invented numbers, and any figure that depends on one is null.

Buy (TEASBench ``active_resource`` mode)::

    lifetime_h   = base_lifetime_h (5 yr) x utilisation (0.9)
    gpu_$/h      = gpu_$ x N x 1.2 / lifetime_h + gpu_W x N / 1000 x $/kWh
    cpu_$/h      = cpu_$ x M x 1.2 / lifetime_h + cpu_W x M / 1000 x $/kWh
    cost/task    = (gpu_$/h x llm_active_s + cpu_$/h x tool_wait_s) / 3600 / C

Rent (TEASBench lumped mode; the price per GPU-hour is a run parameter)::

    cost/task    = avg_e2e_latency_s x price x N / 3600 / C

Energy (an estimate from nameplate TDP, following the TEASBench site's method)::

    J/task       = ((gpu_W x N + cpu_W x M) x llm_active_s + idle_W x N x tool_wait_s) / C

``C`` is the Run's average task concurrency. ``llm_active_s`` and ``tool_wait_s``
are per-Task means *measured* by the recording proxy (Tool wait = Task latency
minus its model requests' latency), where TEASBench has to estimate them from
TTFT/TPOT because its metrics files carry no per-request timing.
"""
from __future__ import annotations

from dataclasses import dataclass
import re
from typing import Any, Optional

TEASBENCH_COMMIT = "6b98e2780a540322eef0873e2d89a9ebee1c4b2b"
CATALOG_SOURCE = (f"TEASBench {TEASBENCH_COMMIT[:7]} postprocessing/moe_cost_metrics/hardware_catalog.py "
                  "(GPU_SPECS, CPU_SPECS, GPU_HOST_CPU, GPU_TIER, BUY_TCO_DEFAULTS_BY_TIER)")
FORMULA_SOURCE = (f"TEASBench {TEASBENCH_COMMIT[:7]} postprocessing/agentic_cost_metrics/compute_agentic_cost.py "
                  "(build_buy_pricing, compute_costs_split active_resource, compute_costs_lumped)")

# compute_agentic_cost.py: DEFAULT_ELECTRICITY_USD_PER_KWH, DEFAULT_SCALE_OTHER_CAPITAL.
ELECTRICITY_USD_PER_KWH = 0.15
SCALE_OTHER_CAPITAL = 1.2

# hardware_catalog.py::BUY_TCO_DEFAULTS_BY_TIER.
BUY_TCO_DEFAULTS_BY_TIER = {
    "datacentre": {"base_lifetime_hours": 5 * 365 * 24, "utilisation": 0.9},
    "workstation": {"base_lifetime_hours": 3 * 365 * 24, "utilisation": 0.4},
}

# hardware_catalog.py::GPU_SPECS and GPU_TIER (tier folded in), plus placeholders for
# accelerators this project plans to run that TEASBench does not catalogue.
GPU_SPECS: dict[str, dict[str, Any]] = {
    "a100": {"tier": "datacentre", "price_per_unit_usd": 15000.0,
             "price_source": "https://www.trgdatacenters.com/resource/h100-vs-a100/",
             "tdp_w": 400,
             "tdp_source": "https://lenovopress.lenovo.com/lp1734-thinksystem-nvidia-a100-pcie-40-gpu"},
    "h100": {"tier": "datacentre", "price_per_unit_usd": 27000.0,
             "price_source": "https://www.trgdatacenters.com/resource/nvidia-h100-price/",
             "tdp_w": 700,
             "tdp_source": "https://lenovopress.lenovo.com/lp1732-thinksystem-nvidia-h100-pcie-gen5-gpu"},
    "h200": {"tier": "datacentre", "price_per_unit_usd": 31000.0,
             "price_source": "https://www.trgdatacenters.com/resource/nvidia-h200-price/",
             "tdp_w": 700,
             "tdp_source": "https://lenovopress.lenovo.com/lp1944-nvidia-h200-141gb-gpu"},
    "b200": {"tier": "datacentre", "price_per_unit_usd": 40000.0,
             "price_source": "https://epoch.ai/blog/how-much-does-it-cost-to-train-frontier-ai-models",
             "tdp_w": 1000,
             "tdp_source": "https://images.nvidia.com/aem-dam/Solutions/documents/HGX-B200-PCF-Summary.pdf"},
    "b300": {"tier": "datacentre", "price_per_unit_usd": 37500.0,
             "price_source": "https://tech-insider.org/nvidia-blackwell-gpu-pricing/",
             "tdp_w": 1400,
             "tdp_source": "https://resources.nvidia.com/en-us-blackwell-architecture/blackwell-ultra-data-sheet"},
    "gb10": {"tier": "workstation", "price_per_unit_usd": 3999.0,
             "price_source": "https://www.nvidia.com/en-us/products/workstations/dgx-spark/",
             "tdp_w": 140,
             "tdp_source": "https://docs.nvidia.com/dgx/dgx-spark/hardware.html"},
    "mi355x": {"tier": "datacentre", "price_per_unit_usd": 30000.0,
               "price_source": "https://www.fitmyllm.com/gpu/radeon-instinct-mi355x",
               "tdp_w": 1400,
               "tdp_source": "https://www.amd.com/en/products/accelerators/instinct/mi350/mi355x.html"},
    "blackhole-p150b": {"tier": "workstation", "price_per_unit_usd": 1399.0,
                        "price_source": "https://tenstorrent.com/en/hardware/cards",
                        "tdp_w": 300,
                        "tdp_source": "https://docs.tenstorrent.com/aibs/blackhole/"},
    # Whole integrated system: price and power already include the host, so no 1.2x uplift.
    "cs3": {"tier": "datacentre", "price_per_unit_usd": 1200000.0,
            "price_source": "privately communicated by the hardware developer (Cerebras); no public source",
            "tdp_w": 23000,
            "tdp_source": "https://www.cerebras.ai/blog/cerebras-cs-3-vs-nvidia-b200-2024-ai-accelerators-compared",
            "capital_scale": 1.0},
    # Placeholders: not in the TEASBench catalog.
    "b100": {"tier": None, "price_per_unit_usd": None, "price_source": None, "tdp_w": None, "tdp_source": None,
             "note": "Placeholder: B100 is not in the TEASBench catalog; price, TDP, tier and host CPU unknown."},
    "rtx6000": {"tier": None, "price_per_unit_usd": None, "price_source": None, "tdp_w": None, "tdp_source": None,
                "note": "Placeholder: RTX 6000 is not in the TEASBench catalog; price, TDP, tier and host CPU "
                        "unknown."},
}

# hardware_catalog.py::CPU_SPECS.
CPU_SPECS: dict[str, dict[str, Any]] = {
    "cs3-integrated-host": {
        "model": "Included in complete Cerebras CS-3 system", "price_per_unit_usd": 0.0,
        "price_source": "privately communicated by the hardware developer (Cerebras); no public source",
        "tdp_w": 0,
        "tdp_source": "https://www.cerebras.ai/blog/cerebras-cs-3-vs-nvidia-b200-2024-ai-accelerators-compared"},
    "gb10-soc": {
        "model": "Arm Cortex-X925/A725 integrated in NVIDIA GB10", "price_per_unit_usd": 0.0,
        "price_source": "https://www.nvidia.com/en-us/products/workstations/dgx-spark/",
        "tdp_w": 0, "tdp_source": "https://docs.nvidia.com/dgx/dgx-spark/hardware.html"},
    "epyc-7713p": {
        "model": "AMD EPYC 7713P", "price_per_unit_usd": 5010.0,
        "price_source": "https://www.amd.com/en/products/processors/server/epyc/7003-series/amd-epyc-7713p.html",
        "tdp_w": 225,
        "tdp_source": "https://www.amd.com/en/products/processors/server/epyc/7003-series/amd-epyc-7713p.html"},
    "ryzen-9700x": {
        "model": "AMD Ryzen 7 9700X", "price_per_unit_usd": 359.0,
        "price_source": "https://shop-us-en.amd.com/amd-ryzen-7-9700x-processor/",
        "tdp_w": 65,
        "tdp_source": "https://www.amd.com/en/products/processors/desktops/ryzen/9000-series/amd-ryzen-7-9700x.html"},
    "xeon-8468": {
        "model": "Intel Xeon Platinum 8468", "price_per_unit_usd": 7214.0,
        "price_source": "https://www.intel.com/content/www/us/en/products/sku/231735/intel-xeon-platinum-8468-processor-105m-cache-2-10-ghz/specifications.html",
        "tdp_w": 350,
        "tdp_source": "https://www.intel.com/content/www/us/en/products/sku/231735/intel-xeon-platinum-8468-processor-105m-cache-2-10-ghz/specifications.html"},
    "xeon-8558": {
        "model": "Intel Xeon Platinum 8558", "price_per_unit_usd": 5208.0,
        "price_source": "https://www.intel.com/content/www/us/en/products/sku/237255/intel-xeon-platinum-8558-processor-260m-cache-2-10-ghz/specifications.html",
        "tdp_w": 330,
        "tdp_source": "https://www.intel.com/content/www/us/en/products/sku/237255/intel-xeon-platinum-8558-processor-260m-cache-2-10-ghz/specifications.html"},
}

# hardware_catalog.py::GPU_HOST_CPU: (CPUs per node, CPU key). Placeholders have none.
GPU_HOST_CPU: dict[str, tuple[int, str]] = {
    "a100": (2, "xeon-8468"),
    "h100": (2, "xeon-8468"),
    "h200": (2, "xeon-8468"),
    "b200": (2, "xeon-8468"),
    "b300": (2, "xeon-8558"),
    "gb10": (1, "gb10-soc"),
    "mi355x": (2, "epyc-7713p"),
    "blackhole-p150b": (1, "ryzen-9700x"),
    "cs3": (1, "cs3-integrated-host"),
}

# Per-accelerator draw during Tool wait. TEASBench has no idle-draw figure for any part,
# so every entry is a placeholder and energy stays null until one is sourced.
IDLE_DRAW_NOTE = "Placeholder: TEASBench has no idle-draw figure; energy is null until one is sourced."
GPU_IDLE_DRAW_W: dict[str, Optional[float]] = {key: None for key in GPU_SPECS}


@dataclass(frozen=True)
class Hardware:
    """One catalog entry resolved for a Run's hardware label. ``None`` fields are placeholders."""
    key: str
    tier: Optional[str]
    gpu_price_usd: Optional[float]
    gpu_price_source: Optional[str]
    gpu_tdp_w: Optional[float]
    gpu_tdp_source: Optional[str]
    capital_scale: float
    num_cpus: Optional[int]
    cpu_key: Optional[str]
    cpu_model: Optional[str]
    cpu_price_usd: Optional[float]
    cpu_price_source: Optional[str]
    cpu_tdp_w: Optional[float]
    cpu_tdp_source: Optional[str]
    idle_draw_w_per_gpu: Optional[float]
    notes: tuple[str, ...] = ()


def _normalise(label: str) -> str:
    return re.sub(r"[^a-z0-9]", "", label.lower())


_BY_LABEL = {_normalise(key): key for key in GPU_SPECS}


def catalog_key(label: str) -> Optional[str]:
    """The catalog key for a run-config hardware label ('H100', 'RTX 6000', 'mi355x'), or None."""
    return _BY_LABEL.get(_normalise(label))


def resolve_hardware(label: str) -> Optional[Hardware]:
    """The catalog entry for a hardware label; None when the label is not catalogued."""
    key = catalog_key(label)
    if key is None:
        return None
    gpu = GPU_SPECS[key]
    num_cpus, cpu_key = GPU_HOST_CPU.get(key, (None, None))
    cpu = CPU_SPECS.get(cpu_key, {}) if cpu_key else {}
    notes = [gpu["note"]] if gpu.get("note") else []
    if GPU_IDLE_DRAW_W.get(key) is None:
        notes.append(IDLE_DRAW_NOTE)
    return Hardware(
        key=key, tier=gpu.get("tier"),
        gpu_price_usd=gpu.get("price_per_unit_usd"), gpu_price_source=gpu.get("price_source"),
        gpu_tdp_w=gpu.get("tdp_w"), gpu_tdp_source=gpu.get("tdp_source"),
        capital_scale=gpu.get("capital_scale", SCALE_OTHER_CAPITAL),
        num_cpus=num_cpus, cpu_key=cpu_key, cpu_model=cpu.get("model"),
        cpu_price_usd=cpu.get("price_per_unit_usd"), cpu_price_source=cpu.get("price_source"),
        cpu_tdp_w=cpu.get("tdp_w"), cpu_tdp_source=cpu.get("tdp_source"),
        idle_draw_w_per_gpu=GPU_IDLE_DRAW_W.get(key), notes=tuple(notes),
    )


def _safe_div(numerator: Optional[float], denominator: Optional[float]) -> Optional[float]:
    if numerator is None or denominator is None or denominator <= 0:
        return None
    return numerator / denominator


def buy_cost(hw: Hardware, num_gpus: int, *, llm_active_s: Optional[float], tool_wait_s: Optional[float],
             concurrency: float) -> dict[str, Any]:
    """TEASBench buy TCO, active-resource attribution, amortised over average task concurrency."""
    tco = BUY_TCO_DEFAULTS_BY_TIER.get(hw.tier) if hw.tier else None
    priced = (tco is not None and None not in (hw.gpu_price_usd, hw.gpu_tdp_w, hw.num_cpus, hw.cpu_price_usd,
                                               hw.cpu_tdp_w))
    out: dict[str, Any] = {
        "base_lifetime_hours": tco["base_lifetime_hours"] if tco else None,
        "utilisation": tco["utilisation"] if tco else None,
        "lifetime_hours": tco["base_lifetime_hours"] * tco["utilisation"] if tco else None,
        "scale_other_capital": hw.capital_scale,
        "electricity_usd_per_kwh": ELECTRICITY_USD_PER_KWH,
        "gpu": {"key": hw.key, "num": num_gpus, "price_per_unit_usd": hw.gpu_price_usd,
                "price_source": hw.gpu_price_source, "tdp_w": hw.gpu_tdp_w, "tdp_source": hw.gpu_tdp_source,
                "effective_hourly_rate_usd": None},
        "cpu": {"key": hw.cpu_key, "model": hw.cpu_model, "num": hw.num_cpus,
                "price_per_unit_usd": hw.cpu_price_usd, "price_source": hw.cpu_price_source,
                "tdp_w": hw.cpu_tdp_w, "tdp_source": hw.cpu_tdp_source, "effective_hourly_rate_usd": None},
        "gpu_billable_s": llm_active_s,
        "cpu_billable_s": tool_wait_s,
        "gpu_cost_per_task_usd": None,
        "cpu_cost_per_task_usd": None,
        "cost_per_task_usd": None,
        "tasks_per_usd": None,
    }
    if not priced:
        return out
    lifetime_h = out["lifetime_hours"]
    # compute_agentic_cost.py::build_buy_pricing: capital amortisation + energy, per hour.
    gpu_rate = (hw.gpu_price_usd * num_gpus * hw.capital_scale / lifetime_h
                + hw.gpu_tdp_w * num_gpus / 1000.0 * ELECTRICITY_USD_PER_KWH)
    cpu_rate = (hw.cpu_price_usd * hw.num_cpus * hw.capital_scale / lifetime_h
                + hw.cpu_tdp_w * hw.num_cpus / 1000.0 * ELECTRICITY_USD_PER_KWH)
    out["gpu"]["effective_hourly_rate_usd"] = gpu_rate
    out["cpu"]["effective_hourly_rate_usd"] = cpu_rate
    if llm_active_s is None or tool_wait_s is None:
        return out
    # compute_costs_split, active_resource: hourly rates divided by concurrency.
    c = max(concurrency, 1.0)
    gpu_task = llm_active_s * gpu_rate / 3600.0 / c
    cpu_task = tool_wait_s * cpu_rate / 3600.0 / c
    out.update(gpu_cost_per_task_usd=gpu_task, cpu_cost_per_task_usd=cpu_task,
               cost_per_task_usd=gpu_task + cpu_task, tasks_per_usd=_safe_div(1.0, gpu_task + cpu_task))
    return out


def rent_cost(num_gpus: int, *, price_per_gpu_hour_usd: Optional[float], e2e_s: Optional[float],
              concurrency: float) -> dict[str, Any]:
    """TEASBench rent cost (lumped GPU+host rate), amortised over average task concurrency."""
    hourly = price_per_gpu_hour_usd * num_gpus if price_per_gpu_hour_usd is not None else None
    cost = None
    if hourly is not None and e2e_s is not None:
        # compute_costs_lumped: price per second divided by concurrency.
        cost = e2e_s * hourly / 3600.0 / max(concurrency, 1.0)
    return {
        "price_per_gpu_hour_usd": price_per_gpu_hour_usd,
        "total_hourly_rate_usd": hourly,
        "billable_s": e2e_s,
        "cost_per_task_usd": cost,
        "tasks_per_usd": _safe_div(1.0, cost),
        "note": None if price_per_gpu_hour_usd is not None
        else "No rent price: set rent_usd_per_gpu_hour in the run config.",
    }


def energy_estimate(hw: Optional[Hardware], num_gpus: int, *, llm_active_s: Optional[float],
                    tool_wait_s: Optional[float], output_tokens: Optional[float],
                    concurrency: float) -> dict[str, Any]:
    """Nameplate-TDP energy estimate per Task; null when any input is a placeholder."""
    gpu_w = hw.gpu_tdp_w * num_gpus if hw is not None and hw.gpu_tdp_w is not None else None
    cpu_w = (hw.cpu_tdp_w * hw.num_cpus
             if hw is not None and hw.cpu_tdp_w is not None and hw.num_cpus is not None else None)
    idle_w = (hw.idle_draw_w_per_gpu * num_gpus
              if hw is not None and hw.idle_draw_w_per_gpu is not None else None)
    joules = None
    if None not in (gpu_w, cpu_w, idle_w, llm_active_s, tool_wait_s):
        joules = ((gpu_w + cpu_w) * llm_active_s + idle_w * tool_wait_s) / max(concurrency, 1.0)
    return {
        "is_estimate": True,
        "basis": "nameplate",
        "gpu_tdp_w_total": gpu_w,
        "host_cpu_tdp_w_total": cpu_w,
        "idle_draw_w_total": idle_w,
        "llm_active_s": llm_active_s,
        "tool_wait_s": tool_wait_s,
        "joules_per_task": joules,
        "tasks_per_kj": _safe_div(1000.0, joules),
        "decode_tokens_per_joule": _safe_div(output_tokens, joules) if output_tokens is not None else None,
    }


def compute_cost_energy(*, hardware_label: str, num_gpus: int, rent_usd_per_gpu_hour: Optional[float],
                        avg_e2e_latency_s: Optional[float], avg_llm_active_s: Optional[float],
                        avg_tool_wait_s: Optional[float], avg_output_tokens: Optional[float],
                        average_task_concurrency: float,
                        hardware: Optional[Hardware] = None) -> dict[str, dict[str, Any]]:
    """The ``cost`` and ``energy`` sections of ``metrics_`` (new sections; no Phase 1 field changes).

    ``hardware`` overrides the catalog lookup of ``hardware_label`` (for tests).
    """
    hw = hardware if hardware is not None else resolve_hardware(hardware_label)
    notes = list(hw.notes) if hw is not None else [
        f"Hardware label {hardware_label!r} is not in the catalog; buy cost and energy are null."]
    cost: dict[str, Any] = {
        "source": f"{FORMULA_SOURCE}; catalog: {CATALOG_SOURCE}. Ported, no TEASBench dependency.",
        "hardware_label": hardware_label,
        "catalog_key": hw.key if hw is not None else None,
        "num_gpus": num_gpus,
        "average_task_concurrency": average_task_concurrency,
        "buy_cost_mode": "active_resource",
        "avg_e2e_latency_s": avg_e2e_latency_s,
        "avg_llm_active_s": avg_llm_active_s,
        "avg_tool_wait_s": avg_tool_wait_s,
        "buy": (buy_cost(hw, num_gpus, llm_active_s=avg_llm_active_s, tool_wait_s=avg_tool_wait_s,
                         concurrency=average_task_concurrency) if hw is not None else None),
        "rent": rent_cost(num_gpus, price_per_gpu_hour_usd=rent_usd_per_gpu_hour, e2e_s=avg_e2e_latency_s,
                          concurrency=average_task_concurrency),
        "notes": [n for n in notes if n != IDLE_DRAW_NOTE],
    }
    energy = energy_estimate(hw, num_gpus, llm_active_s=avg_llm_active_s, tool_wait_s=avg_tool_wait_s,
                             output_tokens=avg_output_tokens, concurrency=average_task_concurrency)
    energy["notes"] = notes
    return {"cost": cost, "energy": energy}
