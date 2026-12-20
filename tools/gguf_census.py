#!/usr/bin/env python3
"""Header-only GGUF tensor census: reads tensor METADATA, never tensor payload.

Offline research equipment. A GGUF file stores its complete tensor directory
(name, dimensions, quantisation type, data offset) before any tensor data, so
the per-tensor inventory of a multi-gigabyte artifact can be established from a
prefix of a few megabytes. Input is a local GGUF file or such a prefix. This
tool opens no device and no network connection, executes nothing from the
file, and treats every count, length and offset in it as untrusted.

A census is an inventory. It is not validation of weight values, tokenizer or
numerical parity, not a licence review, and not evidence that any engine can
execute the artifact. Unknown or malformed structure is refused, not guessed.

Acceptance follows the pinned reference loader (llama.cpp@3b7be054
ggml/src/gguf.cpp, read on 2026-12-06; facts re-expressed, no code copied):
keys are non-empty; arrays do not nest; `general.alignment` is a UINT32;
tensor names are shorter than 64 bytes; every tensor's offset equals the
running padded size of the tensors before it, in directory order; a boolean is
any byte, true when non-zero; a zero-element tensor is allowed. This tool is
stricter than that loader in refusing duplicate names, more than four
dimensions, and K-quant rows that are not whole blocks.

Routed experts are recognised only as three-dimensional
`blk.N.<name>_exps.weight` stacks (the layout of the candidate family). A file
that declares experts but stores them differently is reported with a warning,
never silently counted as dense.
"""
import argparse
import hashlib
import json
import re
import struct
import sys

MAGIC = b"GGUF"
SUPPORTED_VERSIONS = (2, 3)
DEFAULT_ALIGNMENT = 32
MAX_DIMS = 4
MAX_KEY_BYTES = 65535
MAX_COUNT = 1_000_000
MAX_NAME_BYTES = 64          # GGML_MAX_NAME: names must be shorter
ECHO_ARRAY_ELEMENTS = 256    # integer arrays up to this length are echoed, longer ones fingerprinted
DEFAULT_MAX_HEADER_BYTES = 1 << 30

# ggml type id -> (name, weights per block, bytes per block). Ids and block
# geometry are format constants; cross-checked on 2026-12-05 against
# llama.cpp@3b7be054 ggml/include/ggml.h and gguf-py/gguf/constants.py.
# Ids 4, 5, 31-33 and 36-38 were removed from the format and are refused.
GGML_TYPES = {
    0: ("F32", 1, 4), 1: ("F16", 1, 2), 2: ("Q4_0", 32, 18), 3: ("Q4_1", 32, 20),
    6: ("Q5_0", 32, 22), 7: ("Q5_1", 32, 24), 8: ("Q8_0", 32, 34), 9: ("Q8_1", 32, 36),
    10: ("Q2_K", 256, 84), 11: ("Q3_K", 256, 110), 12: ("Q4_K", 256, 144),
    13: ("Q5_K", 256, 176), 14: ("Q6_K", 256, 210), 15: ("Q8_K", 256, 292),
    16: ("IQ2_XXS", 256, 66), 17: ("IQ2_XS", 256, 74), 18: ("IQ3_XXS", 256, 98),
    19: ("IQ1_S", 256, 50), 20: ("IQ4_NL", 32, 18), 21: ("IQ3_S", 256, 110),
    22: ("IQ2_S", 256, 82), 23: ("IQ4_XS", 256, 136), 24: ("I8", 1, 1),
    25: ("I16", 1, 2), 26: ("I32", 1, 4), 27: ("I64", 1, 8), 28: ("F64", 1, 8),
    29: ("IQ1_M", 256, 56), 30: ("BF16", 1, 2), 34: ("TQ1_0", 256, 54),
    35: ("TQ2_0", 256, 66), 39: ("MXFP4", 32, 17), 40: ("NVFP4", 64, 36),
    41: ("Q1_0", 128, 18), 42: ("Q2_0", 64, 18), 43: ("F8_E4M3", 1, 1),
}

# GGUF metadata value type id -> struct format for fixed-size scalars.
SCALAR_FORMATS = {0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i", 6: "<f",
                  10: "<Q", 11: "<q", 12: "<d"}
VT_BOOL, VT_STRING, VT_ARRAY = 7, 8, 9
VALUE_TYPE_NAMES = {0: "UINT8", 1: "INT8", 2: "UINT16", 3: "INT16", 4: "UINT32",
                    5: "INT32", 6: "FLOAT32", 7: "BOOL", 8: "STRING", 9: "ARRAY",
                    10: "UINT64", 11: "INT64", 12: "FLOAT64"}

EXPERT_TENSOR = re.compile(r"^blk\.([0-9]{1,9})\.[A-Za-z0-9_]*_exps\.weight$")
BLOCK_PREFIX = re.compile(r"^blk\.([0-9]{1,9})\.")
NUMBERED_SEGMENT = re.compile(r"(?<=\.)[0-9]+(?=\.)")
INTEGER_VALUE_TYPES = (0, 1, 2, 3, 4, 5, 10, 11)


class CensusError(ValueError):
    """The input is not a GGUF header this tool is prepared to describe."""


class HeaderTruncated(CensusError):
    """The supplied bytes end before the tensor directory does."""


class _Reader:
    """Sequential bounded reader that hashes every header byte it consumes."""

    def __init__(self, stream, max_header_bytes):
        self._stream = stream
        self._limit = max_header_bytes
        self.position = 0
        self.digest = hashlib.sha256()

    def take(self, count):
        if count < 0 or self.position + count > self._limit:
            raise CensusError("header exceeds the %d-byte header bound at offset %d"
                              % (self._limit, self.position))
        data = self._stream.read(count)
        if len(data) != count:
            raise HeaderTruncated(
                "input ends inside the header: needed %d bytes at offset %d, got %d; "
                "supply a longer prefix of the file" % (count, self.position, len(data)))
        self.position += count
        self.digest.update(data)
        return data

    def scalar(self, fmt):
        return struct.unpack(fmt, self.take(struct.calcsize(fmt)))[0]

    def digest_only(self, count, into):
        """Consume count bytes in chunks, feeding a second digest, keeping none."""
        remaining = count
        while remaining:
            chunk = self.take(min(remaining, 1 << 20))
            into.update(chunk)
            remaining -= len(chunk)


def _read_string(reader, limit, what):
    length = reader.scalar("<Q")
    if length > limit:
        raise CensusError("%s length %d exceeds the bound %d" % (what, length, limit))
    return reader.take(length)


def _read_value(reader, value_type, depth, string_limit):
    """Return a JSON-safe description of one metadata value."""
    if value_type in SCALAR_FORMATS:
        value = reader.scalar(SCALAR_FORMATS[value_type])
        if isinstance(value, float) and (value != value or value in (float("inf"), float("-inf"))):
            return {"non_finite_float": repr(value)}
        return value
    if value_type == VT_BOOL:
        return reader.scalar("<B") != 0  # as the reference loader: any non-zero byte is true
    if value_type == VT_STRING:
        raw = _read_string(reader, string_limit, "metadata string")
        try:
            text = raw.decode("utf-8")
        except UnicodeDecodeError:
            text = None
        if text is not None and len(text) <= 256:
            return text
        return {"string_bytes": len(raw), "sha256": hashlib.sha256(raw).hexdigest()}
    if value_type == VT_ARRAY:
        element_type = reader.scalar("<I")
        count = reader.scalar("<Q")
        if element_type not in VALUE_TYPE_NAMES:
            raise CensusError("unknown metadata array element type %d" % element_type)
        if element_type == VT_ARRAY:
            raise CensusError("arrays of arrays are not valid GGUF metadata")
        digest = hashlib.sha256()
        start = reader.position
        values = None
        if element_type in SCALAR_FORMATS or element_type == VT_BOOL:
            fmt = "<B" if element_type == VT_BOOL else SCALAR_FORMATS[element_type]
            width = struct.calcsize(fmt)
            if element_type in INTEGER_VALUE_TYPES and count <= ECHO_ARRAY_ELEMENTS:
                # Short integer arrays carry per-layer geometry (head counts, top-k): echo them.
                data = reader.take(count * width)
                digest.update(data)
                values = [item[0] for item in struct.iter_unpack(fmt, data)]
            else:
                reader.digest_only(count * width, digest)
        else:
            for _ in range(count):
                raw = _read_string(reader, string_limit, "metadata array string")
                digest.update(struct.pack("<Q", len(raw)))
                digest.update(raw)
        # Long arrays (vocabularies, merges, token types) are fingerprinted, never echoed.
        out = {"array_of": VALUE_TYPE_NAMES[element_type], "count": count,
               "encoded_bytes": reader.position - start, "sha256": digest.hexdigest()}
        if values is not None:
            out["values"] = values
        return out
    raise CensusError("unknown metadata value type %d" % value_type)


def tensor_bytes(type_id, dims):
    """Bytes of one tensor under the row-block rule: blocks never straddle rows."""
    if type_id not in GGML_TYPES:
        raise CensusError("unsupported or removed ggml tensor type id %d" % type_id)
    name, block_weights, block_bytes = GGML_TYPES[type_id]
    if len(dims) > MAX_DIMS:
        raise CensusError("tensor has %d dimensions; at most %d are supported" % (len(dims), MAX_DIMS))
    elements = 1
    for extent in dims:
        if type(extent) is not int or extent < 0 or extent >= 1 << 63:
            raise CensusError("tensor dimension %r is not a non-negative 63-bit integer" % (extent,))
        elements *= extent
        if elements >= 1 << 62:
            raise CensusError("tensor element count overflows the supported range")
    # dims[0] is the contiguous (row) dimension in ggml order. Aggregate
    # divisibility is not enough: 2 rows x 128 weights is not one 256-block.
    row = dims[0] if dims else 1  # a zero-dimensional tensor is one element
    if row % block_weights:
        raise CensusError("%s needs rows that are a multiple of %d weights; row length is %d"
                          % (name, block_weights, row))
    return elements // block_weights * block_bytes


def _align_up(value, alignment):
    return (value + alignment - 1) // alignment * alignment


def parse_header(stream, max_header_bytes=DEFAULT_MAX_HEADER_BYTES, string_limit=1 << 26):
    """Parse a GGUF header from a binary stream positioned at byte 0."""
    reader = _Reader(stream, max_header_bytes)
    if reader.take(4) != MAGIC:
        raise CensusError("not a GGUF file: bad magic")
    version = reader.scalar("<I")
    if version not in SUPPORTED_VERSIONS:
        raise CensusError("GGUF version %d is not supported (supported: %s)"
                          % (version, ", ".join(map(str, SUPPORTED_VERSIONS))))
    tensor_count = reader.scalar("<Q")
    kv_count = reader.scalar("<Q")
    if tensor_count > MAX_COUNT or kv_count > MAX_COUNT:
        raise CensusError("implausible counts: %d tensors, %d metadata pairs" % (tensor_count, kv_count))

    metadata = {}
    for _ in range(kv_count):
        key_raw = _read_string(reader, MAX_KEY_BYTES, "metadata key")
        try:
            key = key_raw.decode("utf-8")
        except UnicodeDecodeError:
            raise CensusError("metadata key is not UTF-8")
        if "\0" in key:
            raise CensusError("metadata key contains a NUL byte")
        if not key:
            raise CensusError("metadata key is empty")
        if key in metadata:
            raise CensusError("duplicate metadata key %r" % key)
        value_type = reader.scalar("<I")
        if value_type not in VALUE_TYPE_NAMES:
            raise CensusError("unknown metadata value type %d for key %r" % (value_type, key))
        metadata[key] = {"type": VALUE_TYPE_NAMES[value_type],
                         "value": _read_value(reader, value_type, 0, string_limit)}

    alignment = DEFAULT_ALIGNMENT
    if "general.alignment" in metadata:
        if metadata["general.alignment"]["type"] != "UINT32":
            raise CensusError("general.alignment must be a UINT32, not %s" % metadata["general.alignment"]["type"])
        alignment = metadata["general.alignment"]["value"]
        if type(alignment) is not int or alignment <= 0 or alignment & (alignment - 1):
            raise CensusError("general.alignment %r is not a positive power of two" % (alignment,))

    tensors, seen = [], set()
    for _ in range(tensor_count):
        name_raw = _read_string(reader, MAX_KEY_BYTES, "tensor name")
        try:
            name = name_raw.decode("utf-8")
        except UnicodeDecodeError:
            raise CensusError("tensor name is not UTF-8")
        if "\0" in name:
            raise CensusError("tensor name contains a NUL byte")
        if len(name_raw) >= MAX_NAME_BYTES:
            raise CensusError("tensor name of %d bytes; names must be shorter than %d" % (len(name_raw), MAX_NAME_BYTES))
        if name in seen:
            raise CensusError("duplicate tensor name %r" % name)
        seen.add(name)
        n_dims = reader.scalar("<I")
        if n_dims > MAX_DIMS:
            raise CensusError("tensor %r has %d dimensions; at most %d are supported" % (name, n_dims, MAX_DIMS))
        dims = [reader.scalar("<Q") for _ in range(n_dims)]
        type_id = reader.scalar("<I")
        offset = reader.scalar("<Q")
        try:
            size = tensor_bytes(type_id, dims)
        except CensusError as error:
            raise CensusError("tensor %r: %s" % (name, error))
        if offset % alignment:
            raise CensusError("tensor %r offset %d is not aligned to %d" % (name, offset, alignment))
        elements = 1
        for extent in dims:
            elements *= extent
        tensors.append({"name": name, "dims": dims, "type": GGML_TYPES[type_id][0],
                        "offset": offset, "bytes": size, "elements": elements})

    header_bytes = reader.position
    padding = 0
    previous_end = 0
    for item in tensors:
        # The reference loader requires each offset to equal the running padded size.
        expected = _align_up(previous_end, alignment)
        if item["offset"] != expected:
            raise CensusError("tensor %r has offset %d; the directory order requires %d"
                              % (item["name"], item["offset"], expected))
        padding += expected - previous_end
        previous_end = item["offset"] + item["bytes"]
    return {"version": version, "alignment": alignment, "header_bytes": header_bytes,
            "header_sha256": reader.digest.hexdigest(),
            "data_offset": _align_up(header_bytes, alignment),
            "tensor_data_bytes": previous_end, "inter_tensor_padding_bytes": padding,
            "metadata": metadata, "tensors": tensors}


def _metadata_int(metadata, name, warnings):
    """Scalar integer `<general.architecture>.<name>`, or None with a warning when it is unusable."""
    architecture = metadata.get("general.architecture", {}).get("value")
    if isinstance(architecture, str):
        keys = [architecture + "." + name]
    else:
        # Without an architecture name the key cannot be formed; accept a unique suffix match.
        keys = [key for key in metadata if key.endswith("." + name)]
        if len(keys) > 1:
            warnings.append("general.architecture is missing and %d keys end in .%s; none is used" % (len(keys), name))
            return None
    for key in keys:
        if key in metadata:
            value = metadata[key]["value"]
            if type(value) is int:
                return value
            warnings.append("metadata key %s is not a scalar integer (it is %s); it is not used for the summary"
                            % (key, metadata[key]["type"]))
    return None


def census(header, file_bytes=None):
    """Summarise a parsed header. Sizes are exact for the directory as declared."""
    tensors, metadata = header["tensors"], header["metadata"]
    by_type, families, layers = {}, {}, {}
    warnings, unrecognised, empty = [], [], []
    for item in tensors:
        if not item["elements"]:
            empty.append(item["name"])
        if "exps" in item["name"] and not (EXPERT_TENSOR.match(item["name"]) and len(item["dims"]) == 3):
            unrecognised.append(item["name"])
        slot = by_type.setdefault(item["type"], {"tensors": 0, "bytes": 0, "elements": 0})
        slot["tensors"] += 1
        slot["bytes"] += item["bytes"]
        slot["elements"] += item["elements"]
        family = NUMBERED_SEGMENT.sub("*", item["name"])
        entry = families.setdefault(family, {"tensors": 0, "bytes": 0, "elements": 0, "types": {}, "shapes": {}})
        entry["tensors"] += 1
        entry["bytes"] += item["bytes"]
        entry["elements"] += item["elements"]
        entry["types"][item["type"]] = entry["types"].get(item["type"], 0) + 1
        shape = "x".join(map(str, item["dims"]))
        entry["shapes"][shape] = entry["shapes"].get(shape, 0) + 1
        block = BLOCK_PREFIX.match(item["name"])
        if block:
            layer = layers.setdefault(int(block.group(1)),
                                      {"expert_bytes": 0, "expert_count": None, "all_bytes": 0,
                                       "routed_tensor_bytes": 0, "dense_bytes": 0, "expert_types": []})
            layer["all_bytes"] += item["bytes"]
            if EXPERT_TENSOR.match(item["name"]) and len(item["dims"]) == 3:
                experts = item["dims"][2]
                if layer["expert_count"] not in (None, experts):
                    raise CensusError("layer %d expert tensors disagree on the expert count" % int(block.group(1)))
                layer["expert_count"] = experts
                # The expert index is the outermost dimension, so one expert is a
                # contiguous slice; block-aligned rows make the division exact.
                if experts:
                    layer["expert_bytes"] += item["bytes"] // experts
                else:
                    warnings.append("empty expert stack %s has zero experts; no per-expert slice" % item["name"])
                layer["routed_tensor_bytes"] += item["bytes"]
                layer["expert_types"].append(item["type"])
            else:
                layer["dense_bytes"] += item["bytes"]

    total = sum(item["bytes"] for item in tensors)
    if empty:
        warnings.append("%d tensor(s) have zero elements, e.g. %s" % (len(empty), empty[0]))
    if unrecognised:
        warnings.append("%d tensor name(s) contain 'exps' but are not three-dimensional blk.N.*_exps.weight "
                        "stacks and are counted as non-routed, e.g. %s" % (len(unrecognised), unrecognised[0]))
    # Trailing blocks that a loader does not execute in the main pass (multi-token
    # prediction heads) are payload, not per-token routed weights: keep them apart.
    block_count = _metadata_int(metadata, "block_count", warnings)
    auxiliary_count = _metadata_int(metadata, "nextn_predict_layers", warnings) or 0
    auxiliary = set()
    if auxiliary_count:
        if block_count is None or auxiliary_count > block_count:
            raise CensusError("nextn_predict_layers=%d is inconsistent with block_count=%r"
                              % (auxiliary_count, block_count))
        auxiliary = {index for index in layers if index >= block_count - auxiliary_count}
    if block_count is not None:
        beyond = sorted(index for index in layers if index >= block_count)
        if beyond:
            warnings.append("tensors name layers %s at or beyond the declared block_count %d"
                            % (beyond, block_count))
    auxiliary_bytes = sum(layers[index]["all_bytes"] for index in auxiliary)
    routed_layers = {index: layer for index, layer in layers.items()
                     if layer["expert_count"] and index not in auxiliary}
    routed_bank = sum(layer["routed_tensor_bytes"] for layer in routed_layers.values())
    top_k = _metadata_int(metadata, "expert_used_count", warnings)
    declared_experts = _metadata_int(metadata, "expert_count", warnings)
    for index, layer in sorted(routed_layers.items()):
        if declared_experts is not None and layer["expert_count"] != declared_experts:
            warnings.append("layer %d stacks %d experts but metadata declares %d"
                            % (index, layer["expert_count"], declared_experts))
    if declared_experts and not routed_layers:
        warnings.append("metadata declares %d experts but no routed expert stack was recognised: "
                        "the routed/non-routed split below is not meaningful for this file" % declared_experts)
    if top_k is not None and routed_layers and top_k > min(layer["expert_count"] for layer in routed_layers.values()):
        warnings.append("expert_used_count %d exceeds the experts stacked in a layer; selected bytes are not reported" % top_k)
        top_k = None
    routed = None
    if routed_layers:
        sizes = sorted({layer["expert_bytes"] for layer in routed_layers.values()})
        routed = {"routed_layers": len(routed_layers),
                  "experts_per_layer": sorted({layer["expert_count"] for layer in routed_layers.values()}),
                  "distinct_expert_bytes": sizes,
                  "routed_bank_bytes": routed_bank,
                  "selected_experts_per_layer_from_metadata": top_k,
                  "selected_routed_bytes_per_token": None if top_k is None else
                  top_k * sum(layer["expert_bytes"] for layer in routed_layers.values()),
                  "per_layer": [{"layer": index, "expert_bytes": layer["expert_bytes"],
                                 "expert_count": layer["expert_count"],
                                 "expert_tensor_types": sorted(layer["expert_types"]),
                                 "dense_bytes": layer["dense_bytes"]}
                                for index, layer in sorted(routed_layers.items())]}
    # Writers pad the header and each tensor to the alignment; whether the padding
    # after the final byte is present varies, so both sizes are acceptable.
    expected_sizes = sorted({header["data_offset"] + header["tensor_data_bytes"],
                             header["data_offset"] + _align_up(header["tensor_data_bytes"], header["alignment"])}
                            | ({header["header_bytes"]} if not tensors else set()))
    size_check = None
    if file_bytes is not None:
        size_check = {"declared_file_bytes": file_bytes, "consistent": file_bytes in expected_sizes}
        if file_bytes not in expected_sizes:
            warnings.append("file size %d does not equal header + tensor data (%s)"
                            % (file_bytes, " or ".join(map(str, expected_sizes))))
    scalars = {key: entry["value"] for key, entry in sorted(metadata.items())
               if not isinstance(entry["value"], dict)}
    fingerprints = {key: entry["value"] for key, entry in sorted(metadata.items())
                    if isinstance(entry["value"], dict)}
    return {"kind": "GGUF_HEADER_CENSUS_NOT_WEIGHT_VALIDATION",
            "gguf_version": header["version"], "alignment": header["alignment"],
            "header_bytes": header["header_bytes"], "header_sha256": header["header_sha256"],
            "tensor_data_offset": header["data_offset"],
            "tensor_count": len(tensors), "tensor_data_bytes": header["tensor_data_bytes"],
            "tensor_payload_bytes": total,
            "tensor_elements": sum(item["elements"] for item in tensors),
            "inter_tensor_padding_bytes": header["inter_tensor_padding_bytes"],
            "expected_file_bytes": expected_sizes, "file_size_check": size_check,
            "by_type": {name: by_type[name] for name in sorted(by_type)},
            "routed_experts": routed,
            "auxiliary_layers": sorted(auxiliary), "auxiliary_layer_bytes": auxiliary_bytes,
            "non_routed_tensor_bytes": total - routed_bank - auxiliary_bytes,
            "families": [{"family": family, "tensors": entry["tensors"], "bytes": entry["bytes"],
                          "elements": entry["elements"], "types": entry["types"], "shapes": entry["shapes"]}
                         for family, entry in sorted(families.items(), key=lambda pair: -pair[1]["bytes"])],
            "metadata_scalars": scalars, "metadata_fingerprints": fingerprints,
            "warnings": warnings,
            "excludes": ["tensor values and checksums of tensor data", "numerical or tokenizer parity",
                         "runtime memory, scratch and state", "alignment padding added by any repacking",
                         "licence review", "whether any engine supports these tensors"]}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("gguf", help="local GGUF file, or a prefix of one that contains the whole header")
    parser.add_argument("--file-bytes", type=int, default=None,
                        help="true size of the complete file, to check against the directory when only a prefix is supplied")
    parser.add_argument("--tensors", action="store_true", help="also list every tensor (name, dims, type, offset, bytes)")
    parser.add_argument("--max-header-bytes", type=int, default=DEFAULT_MAX_HEADER_BYTES)
    args = parser.parse_args(argv)
    try:
        with open(args.gguf, "rb") as stream:
            header = parse_header(stream, args.max_header_bytes)
        report = census(header, args.file_bytes)
    except (CensusError, OSError) as error:
        print("gguf_census: REFUSED: %s" % error, file=sys.stderr)
        return 2
    if args.tensors:
        report["tensors"] = header["tensors"]
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
