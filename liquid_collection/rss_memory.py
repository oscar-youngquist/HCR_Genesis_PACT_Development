"""Low-frequency host-side device memory sampling; never synchronizes CUDA."""
import os
import ctypes
import threading

class DeviceMemorySampler:
    def __init__(self):
        self.stop=threading.Event();self.samples=[];self.error=None
        self.gpu=os.environ.get('CUDA_VISIBLE_DEVICES','0').split(',')[0]
        self.thread=threading.Thread(target=self._run,daemon=True)
    def _run(self):
        # Direct NVML avoids spawning nvidia-smi processes during cold kernel
        # compilation. No CUDA calls, device sync or extra Python dependency.
        class Memory(ctypes.Structure):
            _fields_=[('total',ctypes.c_ulonglong),('free',ctypes.c_ulonglong),('used',ctypes.c_ulonglong)]
        lib=None;initialized=False
        try:
            lib=ctypes.CDLL('libnvidia-ml.so.1')
            def check(code):
                if code:raise RuntimeError(f'NVML error {code}')
            check(lib.nvmlInit_v2());initialized=True
            handle=ctypes.c_void_p()
            if self.gpu.isdigit():check(lib.nvmlDeviceGetHandleByIndex_v2(ctypes.c_uint(int(self.gpu)),ctypes.byref(handle)))
            else:check(lib.nvmlDeviceGetHandleByUUID(ctypes.c_char_p(self.gpu.encode()),ctypes.byref(handle)))
            memory=Memory()
            while not self.stop.is_set():
                check(lib.nvmlDeviceGetMemoryInfo(handle,ctypes.byref(memory)))
                self.samples.append(int(memory.used));self.stop.wait(.5)
        except Exception as exc:self.error=str(exc)
        finally:
            if initialized:lib.nvmlShutdown()
    def start(self):self.thread.start()
    def finish(self):
        self.stop.set();self.thread.join()
        return dict(peak_device_used_bytes=max(self.samples) if self.samples else None,
            samples=len(self.samples),sampling_interval_s=.5,error=self.error,
            scope='whole visible physical GPU, includes other processes and driver; sampled peak, not allocation-exact')
