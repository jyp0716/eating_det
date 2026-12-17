"""Minimal synchronous ctypes bindings for the pinned RKNN Runtime 2.5 LP64 API."""
import ctypes as C

U = C.c_uint32
I = C.c_int32
P = C.c_void_p
CTX = C.c_uint64


class InputOutputNum(C.Structure):
    _fields_ = [("n_input", U), ("n_output", U)]


class TensorAttr(C.Structure):
    _fields_ = [("index", U), ("n_dims", U), ("dims", U * 16), ("name", C.c_char * 256), ("n_elems", U), ("size", U), ("fmt", I), ("type", I), ("qnt_type", I), ("fl", C.c_int8), ("zp", I), ("scale", C.c_float), ("w_stride", U), ("size_with_stride", U), ("pass_through", C.c_uint8), ("h_stride", U)]


class SDKVersion(C.Structure):
    _fields_ = [("api_version", C.c_char * 256), ("drv_version", C.c_char * 256)]


class RKInput(C.Structure):
    _fields_ = [("index", U), ("buf", P), ("size", U), ("pass_through", C.c_uint8), ("type", I), ("fmt", I)]


class RKOutput(C.Structure):
    _fields_ = [("want_float", C.c_uint8), ("is_prealloc", C.c_uint8), ("index", U), ("buf", P), ("size", U)]


class PerfDetail(C.Structure):
    _fields_ = [("perf_data", P), ("data_len", C.c_uint64)]


class PerfRun(C.Structure):
    _fields_ = [("run_duration", C.c_int64)]


def abi_layout():
    return {name: {"size": C.sizeof(cls), "offsets": {f[0]: getattr(cls, f[0]).offset for f in cls._fields_}} for name, cls in [("rknn_tensor_attr", TensorAttr), ("rknn_input", RKInput), ("rknn_output", RKOutput), ("rknn_input_output_num", InputOutputNum), ("rknn_sdk_version", SDKVersion), ("rknn_perf_detail", PerfDetail), ("rknn_perf_run", PerfRun)]}


def bind(path):
    lib = C.CDLL(str(path))
    signatures = {
        "rknn_init": ([C.POINTER(CTX), P, U, U, P], C.c_int),
        "rknn_query": ([CTX, I, P, U], C.c_int),
        "rknn_set_core_mask": ([CTX, I], C.c_int),
        "rknn_inputs_set": ([CTX, U, C.POINTER(RKInput)], C.c_int),
        "rknn_run": ([CTX, P], C.c_int),
        "rknn_outputs_get": ([CTX, U, C.POINTER(RKOutput), P], C.c_int),
        "rknn_outputs_release": ([CTX, U, C.POINTER(RKOutput)], C.c_int),
        "rknn_destroy": ([CTX], C.c_int),
    }
    for name, (args, result) in signatures.items():
        fn = getattr(lib, name)
        fn.argtypes, fn.restype = args, result
    return lib


def describe(attr):
    return {"index": attr.index, "name": bytes(attr.name).decode(errors="replace"), "shape": list(attr.dims[:attr.n_dims]), "n_elems": attr.n_elems, "size": attr.size, "fmt": attr.fmt, "type": attr.type, "qnt_type": attr.qnt_type, "scale": attr.scale, "zero_point": attr.zp}
