"""Keep input arrays on the GPU over several kernel calls.

A kernel copies every numpy array it is given to the GPU, on every call. In
reverse-mode differentiation several kernels read the same large arrays
(neighbour indices, positions, ...). While a :class:`DeviceCopies` is active,
:func:`as_input` copies each of them once.
"""

import weakref

import numpy as np
import quadrants as qd

_active = []


class DeviceCopies:
    """Copies of numpy arrays on the device, made by :func:`as_input` when needed.

    Use it as a context manager, as often as needed: the copies are kept in
    between, until the numpy array or this object is deleted. The arrays must
    not be modified in the meantime.
    """

    def __init__(self):
        """Start without copies."""
        self._copies = {}
        self._program = None

    def __enter__(self):
        """Make this the place where :func:`as_input` keeps its copies."""
        _active.append(self)
        return self

    def __exit__(self, *exc_info):
        """Return to the previous one."""
        _active.pop()

    def get(self, array, dtype):
        """Return the copy of `array` as a Quadrants ndarray of type `dtype`."""
        from quadrants.lang import impl

        program = impl.get_runtime().prog
        if program is not self._program:  # the runtime was initialised again
            self._copies.clear()
            self._program = program
        key = (id(array), dtype)
        if key in self._copies:
            original, copy = self._copies[key]
            if original() is array:
                return copy
        # an id can be used again after its array was deleted
        self._copies = {k: v for k, v in self._copies.items() if v[0]() is not None}
        copy = qd.ndarray({np.float32: qd.f32, np.int32: qd.i32}[dtype], array.shape)
        copy.from_numpy(np.ascontiguousarray(array, dtype=dtype))
        self._copies[key] = weakref.ref(array), copy
        return copy


def current_copies():
    """Return the active :class:`DeviceCopies`, or a new one."""
    return _active[-1] if _active else DeviceCopies()


def _on_gpu():
    from quadrants.lang import impl

    return impl.current_cfg().arch in (qd.metal, qd.vulkan, qd.cuda, qd.amdgpu)


def as_input(array, dtype=np.float32):
    """`array` in the form to pass to a kernel that only reads it.

    A contiguous numpy array of type `dtype`, without copying if `array` is
    one. On a GPU, and with an active :class:`DeviceCopies`, its copy on the
    device.
    """
    if _active and isinstance(array, np.ndarray) and array.size and _on_gpu():
        return _active[-1].get(array, dtype)
    return np.ascontiguousarray(array, dtype=dtype)
