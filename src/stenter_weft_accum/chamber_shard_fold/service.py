from __future__ import annotations

import hashlib
from decimal import Decimal, ROUND_HALF_EVEN
from typing import Dict, Iterable, List, Sequence

from stenter_weft_accum.selvedge_pin_ingest.contracts import CanonicalKey
from stenter_weft_accum.weft_skew_scaler.contracts import NormalizedPinSignal

from .contracts import (
    ChamberScaledSlot,
    KEY_HASH_MODULUS,
    LotScaledDelta,
    SCALE_FACTOR,
    ScaledMicroAccum,
    ShardFoldResult,
)

_SCALE_DEC = Decimal(SCALE_FACTOR)
_MAX_TRACKED_LOTS = 1024


def quantize_scaled_int(value: float) -> int:
    return int((Decimal(repr(value)) * _SCALE_DEC).quantize(Decimal("1"), rounding=ROUND_HALF_EVEN))


def canonical_key_hash128(key: CanonicalKey) -> int:
    digest = hashlib.blake2b(f"{key[0]}|{key[1]}|{key[2]}".encode("utf-8"), digest_size=16).digest()
    return int.from_bytes(digest, "big")


def _combine_slots(a: ChamberScaledSlot, b: ChamberScaledSlot, sign: int = 1) -> ChamberScaledSlot:
    return ChamberScaledSlot(
        a.chamber_idx,
        max(0, a.valid_count + sign * b.valid_count),
        a.masked_count + (b.masked_count if sign > 0 else 0),
        a.width_scaled_sum + sign * b.width_scaled_sum,
        a.skew_scaled_sum + sign * b.skew_scaled_sum,
        a.width_sq_scaled + sign * b.width_sq_scaled,
        a.skew_sq_scaled + sign * b.skew_sq_scaled,
        a.tension_scaled_sum + sign * b.tension_scaled_sum,
    )


def _merge_lot_delta(a: LotScaledDelta, b: LotScaledDelta) -> LotScaledDelta:
    chambers = dict(a.per_chamber)
    for cid, slot in b.per_chamber.items():
        chambers[cid] = _combine_slots(chambers[cid], slot) if cid in chambers else slot
    return LotScaledDelta(
        a.lot_id, a.valid_count + b.valid_count,
        a.width_scaled_sum + b.width_scaled_sum, a.skew_scaled_sum + b.skew_scaled_sum,
        a.width_sq_scaled + b.width_sq_scaled, a.skew_sq_scaled + b.skew_sq_scaled,
        a.cross_scaled + b.cross_scaled, a.tension_scaled_sum + b.tension_scaled_sum,
        (a.key_hash_mod_sum + b.key_hash_mod_sum) % KEY_HASH_MODULUS,
        dict(sorted(chambers.items())),
    )


def empty_scaled_accum(rule_version: int, shard_id: str = "empty") -> ScaledMicroAccum:
    return ScaledMicroAccum(shard_id, rule_version, 0, 0, 0, 0, 0, 0, 0, 0, 0, {}, {}, [])


def compute_accum_parity_digest(accum: ScaledMicroAccum) -> str:
    payload = (
        f"v{accum.rule_version}|n={accum.valid_count}|w={accum.width_scaled_sum}|"
        f"s={accum.skew_scaled_sum}|w2={accum.width_sq_scaled}|s2={accum.skew_sq_scaled}|"
        f"x={accum.cross_scaled}|t={accum.tension_scaled_sum}|kh={accum.key_hash_mod_sum:032x}"
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:20]


class ChamberShardFolder:
    """Deterministic exact-integer folder over canonical (lot_id, chamber_idx, seq_no) shards."""

    def __init__(self, track_lot_deltas: bool = True, max_tracked_lots: int = _MAX_TRACKED_LOTS) -> None:
        self._track_lot_deltas = track_lot_deltas
        self._max_tracked_lots = max(16, max_tracked_lots)

    def fold_shard(
        self, signals: Sequence[NormalizedPinSignal], rule_version: int, shard_id: str = "shard-0"
    ) -> ScaledMicroAccum:
        totals = [0] * 9  # valid, masked, w, s, w2, s2, cross, t, kh
        chamber_acc: Dict[int, List[int]] = {}
        lot_acc: Dict[str, List[int]] = {}
        lot_ch_acc: Dict[str, Dict[int, List[int]]] = {}

        for sig in sorted(signals, key=lambda item: item.canonical_key):
            cb = chamber_acc.setdefault(sig.chamber_idx, [0] * 7)
            if not sig.active:
                totals[1] += 1
                cb[1] += 1
                continue
            wq = quantize_scaled_int(sig.width_residual)
            sq = quantize_scaled_int(sig.skew_residual)
            w2q = quantize_scaled_int(sig.width_residual * sig.width_residual)
            s2q = quantize_scaled_int(sig.skew_residual * sig.skew_residual)
            xq = quantize_scaled_int(sig.width_residual * sig.skew_residual)
            tq = quantize_scaled_int(sig.tension_ratio)
            kh = canonical_key_hash128(sig.canonical_key)

            totals[0] += 1
            totals[2] += wq
            totals[3] += sq
            totals[4] += w2q
            totals[5] += s2q
            totals[6] += xq
            totals[7] += tq
            totals[8] = (totals[8] + kh) % KEY_HASH_MODULUS
            for i, delta in enumerate((1, 0, wq, sq, w2q, s2q, tq)):
                cb[i] += delta

            if self._track_lot_deltas:
                lb = lot_acc.setdefault(sig.lot_id, [0] * 8)
                for i, delta in enumerate((1, wq, sq, w2q, s2q, xq, tq)):
                    lb[i] += delta
                lb[7] = (lb[7] + kh) % KEY_HASH_MODULUS
                lcb = lot_ch_acc.setdefault(sig.lot_id, {}).setdefault(sig.chamber_idx, [0] * 7)
                for i, delta in enumerate((1, 0, wq, sq, w2q, s2q, tq)):
                    lcb[i] += delta

        chamber_slots = {
            cid: ChamberScaledSlot(cid, v[0], v[1], v[2], v[3], v[4], v[5], v[6])
            for cid, v in sorted(chamber_acc.items())
        }
        lot_deltas: Dict[str, LotScaledDelta] = {}
        if self._track_lot_deltas:
            for lot_id in sorted(lot_acc.keys())[-self._max_tracked_lots :]:
                v = lot_acc[lot_id]
                per_ch = {
                    cid: ChamberScaledSlot(cid, cv[0], 0, cv[2], cv[3], cv[4], cv[5], cv[6])
                    for cid, cv in sorted(lot_ch_acc[lot_id].items())
                }
                lot_deltas[lot_id] = LotScaledDelta(lot_id, v[0], v[1], v[2], v[3], v[4], v[5], v[6], v[7], per_ch)

        return ScaledMicroAccum(
            shard_id, rule_version, totals[0], totals[1], totals[2], totals[3],
            totals[4], totals[5], totals[6], totals[7], totals[8], chamber_slots, lot_deltas, [],
        )

    def merge_shards(self, shards: Iterable[ScaledMicroAccum], rule_version: int) -> ShardFoldResult:
        shard_list = list(shards)
        if not shard_list:
            empty = empty_scaled_accum(rule_version, shard_id="merged")
            return ShardFoldResult(rule_version, empty, compute_accum_parity_digest(empty), 0, [])

        totals = [0] * 9
        merged_ch: Dict[int, ChamberScaledSlot] = {}
        merged_lots: Dict[str, LotScaledDelta] = {}
        retracted: set[str] = set()

        for shard in shard_list:
            if shard.rule_version != rule_version:
                raise ValueError(f"Shard {shard.shard_id} rule_version={shard.rule_version} != {rule_version}")
            totals[0] += shard.valid_count
            totals[1] += shard.masked_count
            totals[2] += shard.width_scaled_sum
            totals[3] += shard.skew_scaled_sum
            totals[4] += shard.width_sq_scaled
            totals[5] += shard.skew_sq_scaled
            totals[6] += shard.cross_scaled
            totals[7] += shard.tension_scaled_sum
            totals[8] = (totals[8] + shard.key_hash_mod_sum) % KEY_HASH_MODULUS
            retracted.update(shard.retracted_lots)
            for cid, slot in shard.chamber_slots.items():
                merged_ch[cid] = _combine_slots(merged_ch[cid], slot) if cid in merged_ch else slot
            if self._track_lot_deltas:
                for lot_id, delta in shard.lot_deltas.items():
                    merged_lots[lot_id] = _merge_lot_delta(merged_lots[lot_id], delta) if lot_id in merged_lots else delta

        if len(merged_lots) > self._max_tracked_lots:
            keep = sorted(merged_lots.keys())[-self._max_tracked_lots :]
            merged_lots = {k: merged_lots[k] for k in keep}

        merged = ScaledMicroAccum(
            "merged", rule_version, totals[0], totals[1], totals[2], totals[3],
            totals[4], totals[5], totals[6], totals[7], totals[8],
            dict(sorted(merged_ch.items())), dict(sorted(merged_lots.items())), sorted(retracted),
        )
        return ShardFoldResult(rule_version, merged, compute_accum_parity_digest(merged), len(shard_list), merged.retracted_lots)

    def retract_lot(self, accum: ScaledMicroAccum, lot_id: str) -> ShardFoldResult:
        if lot_id not in accum.lot_deltas:
            return ShardFoldResult(accum.rule_version, accum, compute_accum_parity_digest(accum), 1, list(accum.retracted_lots))
        delta = accum.lot_deltas[lot_id]
        updated_ch = dict(accum.chamber_slots)
        for cid, lot_slot in delta.per_chamber.items():
            if cid in updated_ch:
                updated_ch[cid] = _combine_slots(updated_ch[cid], lot_slot, sign=-1)
        retracted = sorted(set(accum.retracted_lots) | {lot_id})
        updated = ScaledMicroAccum(
            accum.shard_id, accum.rule_version,
            max(0, accum.valid_count - delta.valid_count), accum.masked_count,
            accum.width_scaled_sum - delta.width_scaled_sum,
            accum.skew_scaled_sum - delta.skew_scaled_sum,
            accum.width_sq_scaled - delta.width_sq_scaled,
            accum.skew_sq_scaled - delta.skew_sq_scaled,
            accum.cross_scaled - delta.cross_scaled,
            accum.tension_scaled_sum - delta.tension_scaled_sum,
            (accum.key_hash_mod_sum - delta.key_hash_mod_sum) % KEY_HASH_MODULUS,
            dict(sorted(updated_ch.items())),
            {k: v for k, v in accum.lot_deltas.items() if k != lot_id},
            retracted,
        )
        return ShardFoldResult(updated.rule_version, updated, compute_accum_parity_digest(updated), 1, retracted)
