from torch import Tensor


def encode_payload(payload: dict[str, object]) -> tuple[dict, dict[str, Tensor]]:

    tensors = {}

    def encode(node: object) -> dict:
        if isinstance(node, Tensor):
            key = str(len(tensors))
            tensors[key] = node.detach().cpu().contiguous().clone()
            return {"tensor": key}
        if isinstance(node, dict):
            return {"dict": {key: encode(value) for key, value in node.items()}}
        if isinstance(node, (tuple, list)):
            return {"list": [encode(value) for value in node]}
        return {"scalar": node}

    tree = encode(payload)
    return tree, tensors


def decode_payload(tree: dict[str, object], tensors: dict[str, Tensor]) -> object:
    if "tensor" in tree:
        return tensors[tree["tensor"]]
    if "dict" in tree:
        return {
            key: decode_payload(value, tensors) for key, value in tree["dict"].items()
        }
    if "list" in tree:
        return [decode_payload(value, tensors) for value in tree["list"]]
    return tree["scalar"]
