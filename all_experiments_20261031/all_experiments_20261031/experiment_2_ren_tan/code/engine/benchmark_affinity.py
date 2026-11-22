"""Use one fixed CPU for serial timing; Windows prefers a performance-class core.

Windows layout and efficiency-class semantics:
https://learn.microsoft.com/windows/win32/api/winnt/ns-winnt-processor_relationship
This affects only the current benchmark process, not the system power plan.
"""
import ctypes
import os
import struct


def choose_cpu(cores, allowed):
    eligible=[c for c in cores if c['group']==0 and any(allowed&(1<<i) for i in c['logical_cpus'])]
    if not eligible:raise RuntimeError('No eligible CPU for serial timing')
    highest=max(c['efficiency_class'] for c in eligible)
    candidates=sorted((c for c in eligible if c['efficiency_class']==highest),key=lambda c:min(c['logical_cpus']))
    # Prefer the second physical core, leaving the first available for OS activity.
    core=candidates[min(1,len(candidates)-1)]
    return min(i for i in core['logical_cpus'] if allowed&(1<<i)),highest


def configure_serial_cpu():
    if os.name!='nt':
        if hasattr(os,'sched_getaffinity'):
            allowed=sorted(os.sched_getaffinity(0));cpu=allowed[min(1,len(allowed)-1)]
            os.sched_setaffinity(0,{cpu})
            return dict(applied=True,logical_cpu=cpu,selection='fixed allowed CPU')
        return dict(applied=False,reason='CPU affinity unsupported on this platform')
    if ctypes.sizeof(ctypes.c_void_p)!=8:raise RuntimeError('64-bit Python is required for Windows timing')
    kernel=ctypes.WinDLL('kernel32',use_last_error=True)
    kernel.GetCurrentProcess.restype=ctypes.c_void_p
    kernel.GetProcessAffinityMask.argtypes=[ctypes.c_void_p,ctypes.POINTER(ctypes.c_size_t),ctypes.POINTER(ctypes.c_size_t)]
    kernel.SetProcessAffinityMask.argtypes=[ctypes.c_void_p,ctypes.c_size_t]
    process=kernel.GetCurrentProcess();allowed=ctypes.c_size_t();system=ctypes.c_size_t()
    if not kernel.GetProcessAffinityMask(process,ctypes.byref(allowed),ctypes.byref(system)):
        raise ctypes.WinError(ctypes.get_last_error())
    size=ctypes.c_ulong()
    kernel.GetLogicalProcessorInformationEx(0,None,ctypes.byref(size))
    buffer=ctypes.create_string_buffer(size.value)
    if not kernel.GetLogicalProcessorInformationEx(0,buffer,ctypes.byref(size)):
        raise ctypes.WinError(ctypes.get_last_error())
    raw=buffer.raw;offset=0;cores=[]
    while offset<size.value:
        relationship,length=struct.unpack_from('<II',raw,offset)
        if relationship!=0 or length<48 or offset+length>size.value:
            raise RuntimeError('Unexpected Windows processor-core structure')
        group_count=struct.unpack_from('<H',raw,offset+30)[0]
        if group_count!=1:raise RuntimeError('Unexpected multi-group processor core')
        mask=struct.unpack_from('<Q',raw,offset+32)[0]
        group=struct.unpack_from('<H',raw,offset+40)[0]
        cores.append(dict(efficiency_class=raw[offset+9],group=group,
                          logical_cpus=[i for i in range(64) if mask&(1<<i)]))
        offset+=length
    cpu,efficiency=choose_cpu(cores,allowed.value)
    if not kernel.SetProcessAffinityMask(process,1<<cpu):raise ctypes.WinError(ctypes.get_last_error())
    if not kernel.GetProcessAffinityMask(process,ctypes.byref(allowed),ctypes.byref(system)):
        raise ctypes.WinError(ctypes.get_last_error())
    if allowed.value!=1<<cpu:raise RuntimeError('CPU affinity was not applied')
    return dict(applied=True,logical_cpu=cpu,efficiency_class=efficiency,
                affinity_mask=allowed.value,selection='second available core in highest efficiency class',
                processor_cores=cores)


if __name__=='__main__':
    import json
    print(json.dumps(configure_serial_cpu(),indent=2))
