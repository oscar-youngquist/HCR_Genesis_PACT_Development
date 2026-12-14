"""Incremental speed clipping must not be confused with ordinary torque clipping."""
import importlib.util
from pathlib import Path
import numpy as np
spec = importlib.util.spec_from_file_location('speed_check', Path(__file__).parents[1]/'scripts/check_sysid_speed_limit.py')
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


def test_speed_clipping_and_braking():
    q = np.zeros((1,5))
    dq = np.array([[0.,5.,5.,-5.,5.]])
    command = dict(kp=q,kd=q,q_des=q,dq_des=q,tau_ff=np.array([[20.,8.,-8.,-8.,2.]]))
    requested, constant, applied = module.torque_components(q,dq,command,q,np.array([10.]*5),np.array([10.]*5))
    np.testing.assert_array_equal(constant, [[10.,8.,-8.,-8.,2.]])
    np.testing.assert_array_equal(applied, [[10.,5.,-8.,-5.,2.]])
    np.testing.assert_array_equal(np.abs(applied-constant)>1e-6,[[False,True,False,True,False]])
