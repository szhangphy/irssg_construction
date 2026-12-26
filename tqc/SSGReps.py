import numpy as np
from numpy.linalg import norm, inv, det
import pickle
from itertools import combinations
from rep_utils import *
from SG_utils import *

import argparse
import json

class ssgGroup:
    def __init__(self, ssgNum, group_type):
        assert group_type == 'double' or group_type == 'single'
        self.group_type = group_type
        self.ssgNum =ssgNum
        self.kvec = []
        self.b1 = []
        self.b2 = []
        self.b3 = []
        self.pure_T = []
        self.superCell = []
        self.Gid = ''
        self.rotC = []
        self.tauC = []
        self.spin = []
        self.su2s = []
        self.time_reversal = []
        self.anti_spin = []
        self.anti_rotC = []
        self.anti_tau = []
        self.mul_table = []
        self.factor_su2 = []
        self.factor_trans = []
        self.direct_operation_basis = False
        self.operation_indices = []

    def load_irssg_direct_operations(self, ssg_dic):
        ops = ssg_dic["irssg_operation_table"]
        self.direct_operation_basis = True
        self.superCell = ssg_dic['superCell']
        self.Gid = ssg_dic['Gid']
        self.rotC = [np.rint(np.asarray(rot, dtype=float)).astype(int) for rot in ops["rotations"]]
        self.tauC = [np.asarray(tau, dtype=float) for tau in ops["translations"]]
        self.spin = [np.asarray(spin, dtype=float) for spin in ops["spin_o3"]]
        self.time_reversal = [int(value) for value in ops["time_reversal"]]
        time_rev_mat = np.array([[0.0, -1.0], [1.0, 0.0]], dtype=complex)
        self.su2s = []
        for su2, time_sign in zip(ops["su2"], self.time_reversal):
            su2_array = np.asarray(su2, dtype=complex)
            if time_sign < 0:
                su2_array = su2_array @ time_rev_mat
            self.su2s.append(su2_array)
        self.operation_indices = [int(value) for value in ops.get("operation_indices", range(1, len(self.rotC) + 1))]
        anti_indices = [idx for idx, value in enumerate(self.time_reversal) if value < 0]
        if anti_indices:
            idx = anti_indices[0]
            self.anti_spin = self.spin[idx]
            self.anti_rotC = self.rotC[idx]
            self.anti_tau = self.tauC[idx]
        else:
            self.anti_spin = 0
            self.anti_rotC = 0
            self.anti_tau = 0

    def load_ssg(self, ssg_dic):
        if ssg_dic.get("irssg_direct_operations"):
            self.load_irssg_direct_operations(ssg_dic)
            return

        def uni_or_anti(ssg_dic):
            URot = ssg_dic['URot'][-1]
            QRot = ssg_dic['QRotC']
            QTau = ssg_dic['QTauC']
            uni = 1
            for i, spin in enumerate(URot):
                if det(spin) < 0:
                    uni = -1
                    return [uni, spin, QRot[i], QTau[i]]
            return [uni]
        self.superCell = ssg_dic['superCell']
        self.Gid = ssg_dic['Gid']
        HRot = ssg_dic['HRotC']
        HTau = ssg_dic['HTauC']
        QRot = ssg_dic['QRotC']
        QTau = ssg_dic['QTauC']
        URot = ssg_dic['URot'][-1]
        uni = uni_or_anti(ssg_dic)
        if uni[0] == -1:
            A_spin = uni[1]
            A_rot = uni[2]
            A_tau = uni[3]
            self.anti_spin = A_spin
            self.anti_rotC = A_rot
            self.anti_tau = A_tau
        else:
            self.anti_spin = 0
            self.anti_rotC = 0
            self.anti_tau = 0
        space_rot_uni = []
        space_tau_uni = []
        spin_uni = []
        su2_uni = []
        space_rot_tot = []
        space_tau_tot = []
        spin_tot = []
        su2_tot = []
        time_reversal = []
        for i, hrot in enumerate(HRot):
            htau = HTau[i]
            for j, spin in enumerate(URot):
                if det(spin) > 0:
                    qrot = QRot[j]
                    qtau = QTau[j]
                    rot_new = qrot @ hrot
                    tau_new = qrot @ htau + qtau
                    su2_new = SU2(spin)
                    space_rot_uni.append(rot_new)
                    space_tau_uni.append(tau_new)
                    spin_uni.append(spin)
                    su2_uni.append(su2_new)
                    time_reversal.append(1)
                    space_rot_tot.append(rot_new)
                    space_tau_tot.append(tau_new)
                    spin_tot.append(spin)
                    su2_tot.append(su2_new)

        if uni[0] == -1:
            Time_R = -1j * np.array([[0, -1j], [1j, 0]])
            A_su2 = Time_R @ np.conj(SU2(-A_spin))
            for i,rot in enumerate(space_rot_uni):
                tau = space_tau_uni[i]
                spin = spin_uni[i]
                su2 =  su2_uni[i]
                space_rot_tot.append(A_rot @ rot)
                space_tau_tot.append(A_rot @ tau + A_tau)
                spin_tot.append(A_spin @ spin)
                su2_tot.append(A_su2 @ np.conj(su2))
                time_reversal.append(-1)
        self.rotC = space_rot_tot
        self.tauC = space_tau_tot
        self.spin = spin_tot
        self.su2s = su2_tot
        self.time_reversal = time_reversal

    def load_ssg_2d(self, ssg_dic):
        self.anti_spin = np.array([[1,0,0],[0,1,0],[0,0,-1]])
        self.anti_rotC = np.array([[1,0,0],[0,1,0],[0,0,1]])
        self.anti_tau = np.array([0,0,0])
        self.superCell = ssg_dic['superCell']
        self.Gid = ssg_dic['Gid']
        HRot = ssg_dic['HRotC']
        HTau = ssg_dic['HTauC']
        QRot = ssg_dic['QRotC']
        QTau = ssg_dic['QTauC']
        URot = ssg_dic['URot'][-1]
        space_rot_uni = []
        space_tau_uni = []
        spin_uni = []
        su2_uni = []
        space_rot_tot = []
        space_tau_tot = []
        spin_tot = []
        su2_tot = []
        time_reversal = []
        for i, hrot in enumerate(HRot):
            htau = HTau[i]
            for j, spin in enumerate(URot):
                if det(spin) > 0:
                    qrot = QRot[j]
                    qtau = QTau[j]
                    rot_new = qrot @ hrot
                    tau_new = qrot @ htau + qtau
                    su2_new = SU2(spin)
                else:
                    spin = np.array([[1,0,0],[0,1,0],[0,0,-1]]) @ spin
                    qrot = QRot[j]
                    qtau = QTau[j]
                    rot_new = qrot @ hrot
                    tau_new = qrot @ htau + qtau
                    su2_new = SU2(spin)
                space_rot_uni.append(rot_new)
                space_tau_uni.append(tau_new)
                spin_uni.append(spin)
                su2_uni.append(su2_new)
                time_reversal.append(1)
                space_rot_tot.append(rot_new)
                space_tau_tot.append(tau_new)
                spin_tot.append(spin)
                su2_tot.append(su2_new)

        A_spin = np.array([[1,0,0],[0,1,0],[0,0,-1]])
        A_rot = np.eye(3)
        A_tau = np.array([0,0,0])
        Time_R = -1j * np.array([[0, -1j], [1j, 0]])
        A_su2 = Time_R @ np.conj(SU2(-A_spin))
        for i,rot in enumerate(space_rot_uni):
            tau = space_tau_uni[i]
            spin = spin_uni[i]
            su2 =  su2_uni[i]
            space_rot_tot.append(A_rot @ rot)
            space_tau_tot.append(A_rot @ tau + A_tau)
            spin_tot.append(A_spin @ spin)
            su2_tot.append(A_su2 @ np.conj(su2))
            time_reversal.append(-1)
        self.rotC = space_rot_tot
        self.tauC = space_tau_tot
        self.spin = spin_tot
        self.su2s = su2_tot
        self.time_reversal = time_reversal

    def load_ssg_1d(self, ssg_dic):
        self.anti_spin = np.array([[-1,0,0],[0,1,0],[0,0,1]])
        self.anti_rotC = np.array([[1,0,0],[0,1,0],[0,0,1]])
        self.anti_tau = np.array([0,0,0])
        self.superCell = ssg_dic['superCell']
        self.Gid = ssg_dic['Gid']
        HRot = ssg_dic['HRotC']
        HTau = ssg_dic['HTauC']
        QRot = ssg_dic['QRotC']
        QTau = ssg_dic['QTauC']
        URot = ssg_dic['URot'][-1]
        space_rot_uni = []
        space_tau_uni = []
        spin_uni = []
        su2_uni = []
        space_rot_tot = []
        space_tau_tot = []
        spin_tot = []
        su2_tot = []
        time_reversal = []
        for i, hrot in enumerate(HRot):
            htau = HTau[i]
            for j, spin in enumerate(URot):
                if det(spin) > 0:
                    qrot = QRot[j]
                    qtau = QTau[j]
                    rot_new = qrot @ hrot
                    tau_new = qrot @ htau + qtau
                    su2_new = SU2(spin)
                else:
                    spin = np.array([[-1,0,0],[0,1,0],[0,0,1]]) @ spin
                    qrot = QRot[j]
                    qtau = QTau[j]
                    rot_new = qrot @ hrot
                    tau_new = qrot @ htau + qtau
                    su2_new = SU2(spin)
                spin_c2z = np.array([[-1,0,0],[0,-1,0],[0,0,1]]) @ spin
                su2_c2z = SU2(spin_c2z)
                space_rot_uni.append(rot_new)
                space_tau_uni.append(tau_new)
                spin_uni.append(spin)
                su2_uni.append(su2_new)
                time_reversal.append(1)
                space_rot_tot.append(rot_new)
                space_tau_tot.append(tau_new)
                spin_tot.append(spin)
                su2_tot.append(su2_new)
                space_rot_uni.append(rot_new)
                space_tau_uni.append(tau_new)
                spin_uni.append(spin_c2z)
                su2_uni.append(su2_c2z)
                time_reversal.append(1)
                space_rot_tot.append(rot_new)
                space_tau_tot.append(tau_new)
                spin_tot.append(spin_c2z)
                su2_tot.append(su2_c2z)

        A_spin = np.array([[-1,0,0],[0,1,0],[0,0,1]])
        A_rot = np.eye(3)
        A_tau = np.array([0,0,0])
        Time_R = -1j * np.array([[0, -1j], [1j, 0]])
        A_su2 = Time_R @ np.conj(SU2(-A_spin))
        for i,rot in enumerate(space_rot_uni):
            tau = space_tau_uni[i]
            spin = spin_uni[i]
            su2 =  su2_uni[i]
            space_rot_tot.append(A_rot @ rot)
            space_tau_tot.append(A_rot @ tau + A_tau)
            spin_tot.append(A_spin @ spin)
            su2_tot.append(A_su2 @ np.conj(su2))
            time_reversal.append(-1)
        self.rotC = space_rot_tot
        self.tauC = space_tau_tot
        self.spin = spin_tot
        self.su2s = su2_tot
        self.time_reversal = time_reversal

    def ssg_bz(self):
        if self.direct_operation_basis:
            self.pure_T = [
                np.array([1.0, 0.0, 0.0]),
                np.array([0.0, 1.0, 0.0]),
                np.array([0.0, 0.0, 1.0]),
            ]
            self.b1 = np.array([2 * np.pi, 0.0, 0.0])
            self.b2 = np.array([0.0, 2 * np.pi, 0.0])
            self.b3 = np.array([0.0, 0.0, 2 * np.pi])
            return

        def calculate_reciprocal_lattice(pure_t):
            a1, a2, a3 = pure_t
            V = np.dot(a1, np.cross(a2, a3))
            b1 = (2 * np.pi * np.cross(a2, a3)) / V
            b2 = (2 * np.pi * np.cross(a3, a1)) / V
            b3 = (2 * np.pi * np.cross(a1, a2)) / V
            
            return b1, b2, b3
        tau_col = self.superCell
        gid = self.Gid
        prim_vec = identify_SG_lattice(gid)[1]
        t1 = np.array([tau_col[0][0], tau_col[1][0], tau_col[2][0]]) 
        t2 = np.array([tau_col[0][1], tau_col[1][1], tau_col[2][1]]) 
        t3 = np.array([tau_col[0][2], tau_col[1][2], tau_col[2][2]])
        pure_t = []
        for t_append in [t1, t2, t3]:
            pure_t.append(prim_vec @ t_append)
        self.pure_T = pure_t
        b1, b2, b3 = calculate_reciprocal_lattice(pure_t)
        self.b1 = b1
        self.b2 = b2
        self.b3 = b3

    def get_table(self):
        if self.direct_operation_basis:
            def find_index_direct(rot_new, tau_new, su2_new, t_new):
                for i, rot in enumerate(self.rotC):
                    if norm(rot_new - rot) >= 1e-4 or abs(t_new - self.time_reversal[i]) >= 1e-5:
                        continue
                    tau_diff = np.asarray(tau_new, dtype=float) - np.asarray(self.tauC[i], dtype=float)
                    tau_diff = tau_diff - np.rint(tau_diff)
                    if norm(tau_diff) >= 1e-4:
                        continue
                    su2 = self.su2s[i]
                    if norm(su2_new - su2) < 1e-4:
                        return [i + 1, 1]
                    if norm(su2_new + su2) < 1e-4:
                        return [i + 1, -1]
                print('err of index')
                raise ValueError('cant find index of multiple')

            degree = len(self.rotC)
            multiple_table = np.zeros((degree, degree))
            factor_su2 = np.zeros((degree, degree), dtype=complex)
            for i, rot1 in enumerate(self.rotC):
                su2_1 = self.su2s[i]
                t1 = self.time_reversal[i]
                tau1 = self.tauC[i]
                for j, rot2 in enumerate(self.rotC):
                    su2_2 = self.su2s[j]
                    t2 = self.time_reversal[j]
                    rot_new = rot1 @ rot2
                    tau_new = rot1 @ self.tauC[j] + tau1
                    if t1 < 0:
                        su2_new = su2_1 @ np.conj(su2_2)
                    else:
                        su2_new = su2_1 @ su2_2
                    index = find_index_direct(rot_new, tau_new, su2_new, t1 * t2)
                    multiple_table[i][j] = index[0]
                    factor_su2[i][j] = index[1]
                    if self.group_type == 'single':
                        factor_su2[i][j] = 1
            self.mul_table = multiple_table
            self.factor_su2 = factor_su2
            return

        def find_index(rot_new, tau_new, su2_new, t_new, space_rot, space_tau, su2_list, time_reversal, supercell, gid):
            for i,rot in enumerate(space_rot):
                tau = space_tau[i]
                su2 = su2_list[i]
                t = time_reversal[i]
                if norm(rot_new - rot) < 1e-4 and abs(t - t_new) < 1e-5:
                    id = identity_tau(tau_new, tau, supercell, gid)
                    if id[0]:
                        if norm(su2_new - su2) < 1e-4 or norm(su2_new + su2) < 1e-4:
                            assert norm(su2_new - su2) < 1e-4 or norm(su2_new + su2) < 1e-4
                            if norm(su2_new - su2) < 1e-4:
                                return [int(i+1), 1] 
                            else:
                                return [int(i+1), -1] 
            print('err of index')
            raise ValueError('cant find index of multiple')
        supercell = self.superCell
        gid = self.Gid
        space_rot = self.rotC
        space_tau = self.tauC
        su2 = self.su2s
        time_reversal = self.time_reversal
        degree = len(space_rot)
        multiple_table = np.zeros((degree, degree))
        factor_su2 = np.zeros((degree, degree), dtype=complex)
        for i, rot1 in enumerate(space_rot):
            su2_1 = su2[i]
            t1 = time_reversal[i]
            for j, rot2 in enumerate(space_rot):
                tau2 = space_tau[j]
                su2_2 = su2[j]
                t2 = time_reversal[j]
                rot_new = rot1 @ rot2
                tau1 = space_tau[i]
                tau_new = rot1 @ tau2 + tau1
                if t1 < 0:
                    su2_new = su2_1 @ np.conj(su2_2)
                else:
                    su2_new =  su2_1 @ su2_2
                t_new = t1 * t2
                index = find_index(rot_new, tau_new, su2_new, t_new, space_rot, space_tau, su2, time_reversal, supercell, gid)
                mul_index = index[0]
                multiple_table[i][j] = mul_index
                factor_su2[i][j] = index[1]
                if self.group_type == 'single':
                    factor_su2[i][j] = 1
        self.mul_table = multiple_table
        self.factor_su2 = factor_su2

    def get_trans_factor(self, kpoint):
        time_reversal = self.time_reversal
        degreee = len(time_reversal)
        space_rot = self.rotC
        space_tau = self.tauC
        factor = np.zeros((degreee, degreee),dtype=complex)
        if self.direct_operation_basis:
            kpoint = np.asarray(kpoint, dtype=float)
            for i, rot1 in enumerate(space_rot):
                t1 = time_reversal[i]
                for j, tau2 in enumerate(space_tau):
                    vec = rot1 @ tau2 - t1 * tau2
                    factor[i][j] = np.exp(-2j * np.pi * np.dot(kpoint, vec))
            self.factor_trans = factor
            return

        b1, b2, b3 = self.b1, self.b2, self.b3
        k_conv = kpoint[0] * b1 + kpoint[1] * b2 + kpoint[2] * b3
        for i, rot1 in enumerate(space_rot):
            t1 = time_reversal[i]
            for j, tau2 in enumerate(space_tau):
                f = np.exp( -1j * np.dot(k_conv, rot1 @ tau2 - t1 * tau2))
                factor[i][j] = f
        self.factor_trans = factor


_SSG_STATIC_GROUP_CACHE = {}


def _build_static_ssg_group(ssgNum, group_type, ssg_dic):
    ssg = ssgGroup(ssgNum, group_type)
    if 'P' in ssgNum:
        ssg.load_ssg_2d(ssg_dic)
    elif 'L' in ssgNum:
        ssg.load_ssg_1d(ssg_dic)
    else:
        ssg.load_ssg(ssg_dic)
    ssg.ssg_bz()
    ssg.get_table()
    return ssg


def _clone_static_ssg_group(static_ssg):
    ssg = ssgGroup(static_ssg.ssgNum, static_ssg.group_type)
    for attr in (
        "kvec",
        "b1",
        "b2",
        "b3",
        "pure_T",
        "superCell",
        "Gid",
        "rotC",
        "tauC",
        "spin",
        "su2s",
        "time_reversal",
        "anti_spin",
        "anti_rotC",
        "anti_tau",
        "mul_table",
        "factor_su2",
        "direct_operation_basis",
        "operation_indices",
    ):
        value = getattr(static_ssg, attr)
        if isinstance(value, list):
            value = list(value)
        setattr(ssg, attr, value)
    return ssg


def loadSsgGroup(ssgNum, kvec, group_type, ssg_dic):
    cache_key = (str(ssgNum), group_type, id(ssg_dic))
    static_ssg = _SSG_STATIC_GROUP_CACHE.get(cache_key)
    if static_ssg is None:
        static_ssg = _build_static_ssg_group(ssgNum, group_type, ssg_dic)
        _SSG_STATIC_GROUP_CACHE[cache_key] = static_ssg
    ssg = _clone_static_ssg_group(static_ssg)
    ssg.get_trans_factor(kvec)
    return ssg


def convert_to_serializable(obj):
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    elif isinstance(obj, list):
        return [convert_to_serializable(item) for item in obj]
    return obj


class LittleGroup:
    def __init__(self, ssgNum, kvec, group_type, ssg_dic, need_beautify):
        self.ssg = loadSsgGroup(ssgNum, kvec, group_type, ssg_dic)
        self.need_beautify = need_beautify
        self.ssgNum =ssgNum
        self.kvec = kvec
        self.antiunitary = False
        self.oplist = []
        self.rotC = []
        self.tauC = []
        self.spin = []
        self.su2s = []
        self.time_reversal = []
        self.pure_T = []
        self.mul_table = []
        self.factor = []
        self.regularRep = []
        self.rep_num = 0
        self.character = []
        self.linear_character = []
        self.phase = []
        self.correp_matrix = []
        self.classes = []
        self.subgroup = []
        self.irssg_direct_operations = bool(getattr(self.ssg, "direct_operation_basis", False))
        self.irssg_operation_indices = []
    
    def to_dic_json(self):
        return{
            "ssgNum": self.ssgNum,
            "kvec": convert_to_serializable(self.kvec),
            "rotC": convert_to_serializable(self.rotC),
            "spin": convert_to_serializable(self.spin),
            "su2": convert_to_serializable(self.su2s),
            "timeReversal": convert_to_serializable(self.time_reversal),
            "tauC": convert_to_serializable(self.tauC),
            "character": convert_to_serializable(self.character),
            "repMatrix": convert_to_serializable(self.correp_matrix),
            "torsion": convert_to_serializable(self.torsion),
            "repDegree": convert_to_serializable(self.rep_degree)
        }

    def to_dic_npy(self):
        return{
            "ssgNum": self.ssgNum,
            "kvec": self.kvec,
            "rotC": self.rotC,
            "spin": self.spin,
            "su2": self.su2s,
            "timeReversal": self.time_reversal,
            "tauC": self.tauC,
            "character": self.character,
            "repMatrix": self.correp_matrix,
            "torsion": self.torsion,
            "repDegree": self.rep_degree
        }
    
    def k_op(self):
        def identity_kpoint(kpoint, r, t, pure_t):
            t1, t2, t3 = pure_t
            for tau in pure_t:
                factor = 1 - np.exp( 1j * np.dot(k_conv, -tau + t * r @ tau))
                if abs(factor) > 1e-3:
                    return False
            return True
        ssg = self.ssg
        pure_t = np.array(ssg.pure_T)
        rot = ssg.rotC
        time_reversal = ssg.time_reversal
        self.b1, self.b2, self.b3 = ssg.b1, ssg.b2, ssg.b3
        if getattr(ssg, "direct_operation_basis", False):
            kpoint = np.asarray(self.kvec, dtype=float)
            selected = []
            for i, r in enumerate(rot):
                invrot = np.rint(inv(np.asarray(r, dtype=float))).astype(int)
                if time_reversal[i] == 1:
                    diff = kpoint @ invrot - kpoint
                else:
                    diff = -kpoint @ invrot - kpoint
                if np.sum(np.abs(np.rint(diff) - diff)) <= 1e-5:
                    selected.append(i)
                    if time_reversal[i] < 0:
                        self.antiunitary = True
            self.oplist = (
                [idx for idx in selected if time_reversal[idx] > 0]
                + [idx for idx in selected if time_reversal[idx] < 0]
            )
            self.irssg_operation_indices = [int(ssg.operation_indices[idx]) for idx in self.oplist]
            return

        b1, b2, b3 = self.b1, self.b2, self.b3
        kpoint = self.kvec
        k_conv = kpoint[0] * b1 + kpoint[1] * b2 + kpoint[2] * b3
        kop_list = []
        for i, r in enumerate(rot):
            t= time_reversal[i]
            if identity_kpoint(k_conv, r, t, pure_t):
                kop_list.append(i)
                if t < 0:
                    self.antiunitary = True
        self.oplist = kop_list
        self.irssg_operation_indices = [idx + 1 for idx in self.oplist]
    
    def get_regular_rep_list(self):
        def get_mul_table(table, op_list):
            row = np.size(table, 0)
            col = np.size(table, 1)
            new_table = np.zeros((row, col))
            assert row == col
            for i in range(row):
                for j in range(col):
                    ele = int(table[i][j])
                    new_ele = op_list.index(ele - 1) + 1
                    new_table[i][j] = new_ele
            return new_table
        def regular_rep_from_table(mul_table, factor_table, m):
            degree = np.size(mul_table, 0)
            rep = np.zeros((degree, degree), dtype=complex)
            for i in range(degree):
                mul = mul_table[m][i]
                factor = factor_table[m][i]
                mul = mul - 1
                assert abs(mul-round(mul)) < 1e-4
                mul = round(mul)
                rep[mul][i] = factor
            return rep
        def extract_ordered_submatrix(matrix, indices):
            return np.asarray(matrix)[np.ix_(indices, indices)]
        rep_list = []
        k_op_list = list(self.oplist)
        ssg = self.ssg
        time_reversal_all = ssg.time_reversal
        time_reversal = [time_reversal_all[i] for i in k_op_list]
        if getattr(ssg, "direct_operation_basis", False):
            new_mul_table = extract_ordered_submatrix(ssg.mul_table, k_op_list)
            new_factor_table = extract_ordered_submatrix(ssg.factor_su2, k_op_list)
            new_trans_factor = extract_ordered_submatrix(ssg.factor_trans, k_op_list)
        else:
            new_mul_table = extract_submatrix(ssg.mul_table, k_op_list)
            new_factor_table = extract_submatrix(ssg.factor_su2, k_op_list)
            new_trans_factor = extract_submatrix(ssg.factor_trans, k_op_list)
        new_mul_table = get_mul_table(new_mul_table, k_op_list)
        self.mul_table = new_mul_table.astype(int)
        self.factor = np.multiply(new_factor_table, new_trans_factor)
        for num, op_num in enumerate(k_op_list):
            rep_list.append(regular_rep_from_table(new_mul_table, self.factor, num))
        self.regularRep = rep_list
        self.time_reversal = time_reversal
        self.pure_T = ssg.pure_T
        self.rotC = [ssg.rotC[i] for i in k_op_list]
        self.tauC = [ssg.tauC[i] for i in k_op_list]
        self.spin = [ssg.spin[i] for i in k_op_list]
        self.su2s = [ssg.su2s[i] for i in k_op_list]


    def get_irreducible_rep(self):
        check_ir = False
        loop_num = 0
        while not check_ir and loop_num < 5:
            loop_num = loop_num + 1
            replist = self.regularRep
            degree = len(replist)
            H = generate_random_matrix(degree)
            H_sum = np.zeros((degree, degree))
            for i, rep in enumerate(replist):
                if self.time_reversal[i] > 0:
                    H_sum = H_sum + rep @ H @ inv(rep)
                else:
                    H_sum = H_sum + rep @ np.conj(H) @ inv(rep)
            H_hermitian = H_sum + np.conj(H_sum.T)
            eigenvalues, eigenvectors = np.linalg.eigh(H_hermitian)
            idx = eigenvalues.argsort()[::-1]   
            eigenvalues = eigenvalues[idx]
            eigenvectors = eigenvectors[:,idx]
            block_list = []
            character = []
            repetitions = cal_repetitions(eigenvalues, tolerance = 0.0001)
            assert np.sum(repetitions) == degree
            for i, rep in enumerate(replist):
                if self.time_reversal[i] > 0:
                    block_rep = inv(eigenvectors) @ rep @ eigenvectors
                    block_list.append(block_rep)
                    character.append(calculate_diagonal_sums(block_rep, repetitions))
                else:
                    block_rep = inv(eigenvectors) @ rep @ np.conj(eigenvectors)
                    block_list.append(block_rep)
            character = np.array(character)
            character = character.T
            character_now = []
            row_num = 0
            cor_rep_list =[]
            def character_exist(character_now, ch):
                if character_now == []:
                    return True
                for i in character_now:
                    if norm(i - ch) < 1e-4:
                        return False
                return True
            for r, rep in enumerate(repetitions):
                if character_exist(character_now, character[r]):
                    character_now.append(character[r])
                    cor_rep = []
                    for block_rep in block_list:
                        cor_rep.append(block_rep[row_num:row_num+rep,row_num:row_num+rep])
                    cor_rep_list.append(cor_rep)
                row_num = row_num + rep
            unitary_degree = np.size(character_now, 1)
            linear_character = []
            k_conv = self.b1 * self.kvec[0] + self.b2 * self.kvec[1] + self.b3 * self.kvec[2]
            phase = []
            for uni in range(unitary_degree):
                phase.append(np.exp(-1j * np.dot(k_conv, self.tauC[uni])))
            for rep in character_now:
                ch = []
                for uni in range(unitary_degree):
                    ch.append(rep[uni] * phase[uni])
                linear_character.append(ch)
            n = np.size(character_now, 0)
            def fortran_is_less(ii, jj):
                tol_r = 1e-2
                tol_i = 1e-3
                if np.real(character_now[ii][0]) < np.real(character_now[jj][0]) - tol_r:
                    return True
                if np.real(character_now[ii][0]) > np.real(character_now[jj][0]) + tol_r:
                    return False
                for b in range(1, unitary_degree):
                    if np.real(character_now[ii][b]) > np.real(character_now[jj][b]) + tol_r:
                        return True
                    if np.real(character_now[ii][b]) < np.real(character_now[jj][b]) - tol_r:
                        return False
                    if np.imag(character_now[ii][b]) > np.imag(character_now[jj][b]) + tol_i:
                        return True
                    if np.imag(character_now[ii][b]) < np.imag(character_now[jj][b]) - tol_i:
                        return False
                raise RuntimeError('error character table sorting: should not reach here!')

            sorted_indices = list(range(n))
            for i in range(1, n):
                key = sorted_indices[i]
                j = i - 1
                while j >= 0:
                    if fortran_is_less(key, sorted_indices[j]):
                        sorted_indices[j + 1] = sorted_indices[j]
                        j -= 1
                    else:
                        break
                sorted_indices[j + 1] = key
                

            character = [character_now[i] for i in sorted_indices]
            correp_matrix = [cor_rep_list[i] for i in sorted_indices]
            linear_character = [linear_character[i] for i in sorted_indices]
            rep_num = np.size(character, 0)
            rep_degree = []
            for ch in character:
                rep_degree.append(int(round(np.real(ch[0]))))
                if int(round(np.real(ch[0]))) > 9:
                    print(self.ssgNum)
                    print('degree:', int(round(np.real(ch[0]))))
            self.rep_num = rep_num
            self.rep_degree = rep_degree
            self.character = character
            self.correp_matrix = correp_matrix
            self.linear_character = linear_character
            self.phase = phase
            torsion = []
            if self.antiunitary:
                for ch in character:
                    tor = 0
                    for i, time in enumerate(self.time_reversal):
                        if time > 0:
                            tor = tor + abs(ch[i])**2
                    tor = tor/degree * 2
                    assert abs(tor - np.round(tor)) < 1e-3
                    torsion.append(int(np.round(np.real(tor))))
            else:
                for ch in character:
                    torsion.append(0)
            self.torsion = torsion
            if_all = []
            if self.antiunitary:
                for ch in character:
                    sum_ch = 0
                    for i in range(unitary_degree):
                        kappa1 = ch[i] * np.conj(ch[i])
                        kappa2_omega = self.factor[i+unitary_degree ,i+unitary_degree]
                        kappa2_mul = ch[self.mul_table[i+unitary_degree, i+unitary_degree] - 1]
                        sum_ch = sum_ch + (kappa1 + kappa2_mul * kappa2_omega)/(2*unitary_degree)
                    if abs(sum_ch - 1) > 1e-2:
                        if_all.append(1)
            else:
                for ch in character:
                    sum_ch = 0
                    for i in range(unitary_degree):
                        kappa1 = ch[i] * np.conj(ch[i])
                        sum_ch = sum_ch + kappa1 /unitary_degree
                    if abs(sum_ch - 1) > 1e-2:
                        if_all.append(1)
            if 1 in if_all:
                check_ir = False
                print('retry!!')
                if loop_num == 4:
                    print('something wrong')
            else:
                check_ir = True
        if self.need_beautify:
            correp_matrix = []
            for i in range(rep_num):
                if rep_degree[i] > 1:
                    cc = self.beautify_rep_subgroups(i)
                    
                    correp_matrix.append(cc)
                else:
                    correp_matrix.append(self.correp_matrix[i])
            self.correp_matrix = correp_matrix

        # The current BS/EBR pipeline consumes only character/torsion/rep_degree.
        # Skip the unconditional matrix gauge-fixing pass here; it is expensive and
        # only affects the explicit corep-matrix presentation.



    def beautify_rep_subgroups(self, repnum):
        def are_all_elements_unique(arr, tolerance=1e-4):
            n = len(arr)
            for i in range(n-1):
                if abs(arr[i] - arr[i+1]) < tolerance:
                    return False
            return True
        def is_diagonal_matrix(matrix, threshold=1e-4):
            rows, cols = matrix.shape
            for i in range(rows):
                for j in range(cols):
                    if i != j and abs(matrix[i, j]) > threshold:
                        return False
            return True
        degree = self.rep_degree[repnum]
        subgroups = self.subgroup
        replist = self.correp_matrix[repnum]
        non_diagonal_subgroups = []
        for subg in subgroups:
            for iss, subg_element in enumerate(subg):
                if not is_diagonal_matrix(replist[subg_element]):
                    non_diagonal_subgroups.append(subg)
                    break
        subgroups = non_diagonal_subgroups
        subgroups.append([0])
        torsion =self.torsion[repnum]
        if torsion > 1.1:
            subgroup_old = list(range(len(self.time_reversal)//2))
            H = generate_random_matrix(degree)
            H_sum = np.zeros((degree, degree))
            replist = self.correp_matrix[repnum]
            for i, rep in enumerate(replist):
                if self.time_reversal[i] > 0:
                    H_sum = H_sum + rep @ H @ inv(rep)
            H_hermitian = H_sum + np.conj(H_sum.T)
            eigenvalues, eigenvectors = np.linalg.eigh(H_hermitian)
            idx = eigenvalues.argsort()[::-1]   
            eigenvalues = eigenvalues[idx]
            eigenvectors = eigenvectors[:,idx]
            found  = 0      
            new = []
            for i in range(len(self.time_reversal)):
                if self.time_reversal[i] > 0:
                    new_rep = inv(eigenvectors) @ replist[i] @ eigenvectors
                    new.append(new_rep)
                else:
                    if not found:
                        anti_correp = inv(eigenvectors) @ replist[i] @ np.conj(eigenvectors)
                        anti_correp = list(np.reshape(anti_correp, (degree**2, 1)))
                        for num in anti_correp:
                            if abs(num) > 1e-3:
                                u1factor = np.sqrt(num)
                                break
                        found = 1
                        eigenvectors = eigenvectors * u1factor
                    new.append(inv(eigenvectors) @ replist[i] @ np.conj(eigenvectors))
        else:
            subgroup_old = [-1]
            new = self.correp_matrix[repnum]
            eigenvalues = np.zeros(degree, dtype=complex)
        if are_all_elements_unique(eigenvalues):
            return new
        subgroup_index = 0
        def ainb(a, b):
            for i in a:
                if i not in b:
                    return False
            return True
        def repetitions2matrix(repetitions):
            degree = sum(repetitions)
            if len(repetitions) == 1:
                H = generate_random_matrix(degree)
                return H
            H = np.zeros((degree, degree), dtype= complex)
            left = 0
            for repe in repetitions:
                right = left + repe
                H[left:right, left:right] = generate_random_matrix(repe)
                left = right
            return H
        subgroup_use = subgroups[subgroup_index]

        while subgroup_use != [0]:
            repetitions = cal_repetitions(eigenvalues, 1e-3)
            assert abs(sum(repetitions) - degree) < 1e-3
            H = repetitions2matrix(repetitions)
            replist = new
            H_sum1 = np.zeros((degree, degree))
            H_sum2 = np.zeros((degree, degree))
            for i, rep in enumerate(replist):
                if i in subgroup_use:
                    if self.time_reversal[i] > 0:
                        H_sum1 = H_sum1 + rep @ H @ inv(rep)
                    else:
                        H_sum1 = H_sum1 + rep @ np.conj(H) @ inv(rep)
            for i, rep in enumerate(replist):
                if i in subgroup_old:
                    if self.time_reversal[i] > 0:
                        H_sum2 = H_sum2 + rep @ H @ inv(rep)
                    else:
                        H_sum2 = H_sum2 + rep @ np.conj(H) @ inv(rep)
            H_hermitian1 = H_sum1 + np.conj(H_sum1.T)
            H_hermitian2 = H_sum2 + np.conj(H_sum2.T)


            H_hermitian = H_hermitian1 + 100000 * H_hermitian2
            eigenvalues, eigenvectors = np.linalg.eigh(H_hermitian)
            idx = eigenvalues.argsort()[::-1]   
            eigenvalues = eigenvalues[idx]
            eigenvectors = eigenvectors[:,idx]
            repetitions_new = cal_repetitions(eigenvalues, 1e-3)
            subgroup_old = subgroup_use
            if len(repetitions) == len(repetitions_new):
                subgroup_index = subgroup_index + 1
                subgroup_use= subgroups[subgroup_index]
            else:
                new = []
                for i in range(len(self.time_reversal)):
                    if self.time_reversal[i] > 0:
                        new_rep = inv(eigenvectors) @ replist[i] @ eigenvectors
                        new.append(new_rep)
                    else:
                        new.append(inv(eigenvectors) @ replist[i] @ np.conj(eigenvectors))
                if are_all_elements_unique(eigenvalues):
                    return new
                subgroups_new = []
                for s in subgroups:
                    if len(s) < len(subgroup_use) and ainb(s, subgroup_use):
                        if not all(is_diagonal_matrix(new[ss]) for ss in s):
                            subgroups_new.append(s)
                subgroups_new.append([0])
                if subgroups_new == []:
                    return new
                subgroups = subgroups_new
                subgroup_index = 0
                subgroup_use = subgroups[subgroup_index]
        return new
                

    def solve_factor(self, repnum):
        def find_position(uni, pos1, pos2, replist, time_reversal):
            for ir, rep in enumerate(replist):
                if abs(uni - time_reversal[ir]) < 1e-3:
                    position = rep[pos1, pos2]
                    if abs(position) > 1e-2 and abs(abs(position)-1) < 1e-3:
                        return position
            print('cant find the position')
            return 1

        def find_position_unitary(pos1, pos2, replist):
            for rep in replist:
                position = rep[pos1, pos2]
                if abs(position) > 1e-2 and abs(abs(position)-1) < 1e-3:
                    return position
            print('cant find the position')
            return 1

        def solve_factor_unitary(replist, degree):
            factors = np.zeros(degree, dtype = complex)
            factors[0] = 1
            for ifactor in range(degree - 1):
                factors[ifactor + 1] = find_position_unitary(ifactor+1,  0, replist)
            factor_matrix = np.diag(factors)
            return do_similar_transform(replist, [1]*1000, factor_matrix)

        def solve_factor_torsion_1(replist, time_reversal, degree):
            factors = np.zeros(degree, dtype=complex)
            factors[0] = 1
            for ifactor in range(degree - 1):
                factors[ifactor + 1] = find_position(1, ifactor+1,  0, replist, time_reversal)
            factor_matrix = np.array(np.diag(factors))
            replist =  do_similar_transform(replist, time_reversal, factor_matrix)
            alpha = find_position(-1, 0, 0, replist, time_reversal)
            alpha = np.sqrt(alpha)
            return do_similar_transform(replist, time_reversal, np.diag(np.array(degree * [alpha])))



        def do_similar_transform(replist, time_reversal, factor):
            new_rep_list = []
            if np.size(factor, 0) == 1:
                for ir, rep in enumerate(replist):
                    if time_reversal[ir] > 0:
                        new_rep_list.append(np.conj(factor) * rep * factor)
                    else:
                        new_rep_list.append(np.conj(factor) * rep * np.conj(factor))
                return new_rep_list

            for ir, rep in enumerate(replist):
                if time_reversal[ir] > 0:
                    new_rep_list.append(inv(factor) @ rep @ factor)
                else:
                    new_rep_list.append(inv(factor) @ rep @ inv(factor))
            return new_rep_list

        def find_index_class(a_index, h_index, mul_table):
            degree = np.size(mul_table, 0)
            for i in range(degree):
                if mul_table[i, a_index] == 1:
                    inverse_a = i
                    break
            a_inverse_h = mul_table[inverse_a, h_index] - 1
            return mul_table[a_inverse_h, a_index] - 1
        
        def is_diagonal_matrix(matrix, threshold=1e-4):
            rows, cols = matrix.shape
            for i in range(rows):
                for j in range(cols):
                    if i != j and abs(matrix[i, j]) > threshold:
                        return False
            return True
        
        def find_multiplier(a, b, mul_table):
            degree = np.size(mul_table, 0)
            for i in range(degree):
                if b == mul_table[a, i] - 1:
                    return i

        def Dh_to_replist_torsion_2(Dh_list, Dh_degree, time_reversal, mul_table, factor_table):
            find_diagonal = False
            for ia, itt in enumerate(time_reversal):
                if itt < 0 and not find_diagonal:
                    index_aa = mul_table[ia, ia] - 1
                    if is_diagonal_matrix(Dh_list[index_aa]):
                        U_a = np.block([[np.zeros((Dh_degree,Dh_degree)), factor_table[ia, ia]* Dh_list[index_aa]], [np.eye(Dh_degree), np.zeros((Dh_degree,Dh_degree))]])
                        anti_index = ia
                        find_diagonal = True
            if not find_diagonal:
                anti_index = len(time_reversal)//2
                ia = anti_index
                index_aa = mul_table[ia, ia] - 1
                U_a = np.block([[np.zeros((Dh_degree,Dh_degree)), factor_table[ia, ia]* Dh_list[index_aa]], [np.eye(Dh_degree), np.zeros((Dh_degree,Dh_degree))]])
            index_a = anti_index
            Eh_list = []
            for irr, _Dh in enumerate(Dh_list):
                aha = find_index_class(index_a, irr, mul_table)
                Eh = np.conj(factor_table[irr, index_a] / factor_table[index_a, aha]) * Dh_list[aha]
                Eh_list.append(Eh)
            new_rep_list = []
            uni_rep_list = []
            for ir, _rep in enumerate(time_reversal):
                if time_reversal[ir] > 0:
                    Uh = np.block([[Dh_list[ir], np.zeros((Dh_degree,Dh_degree))], [np.zeros((Dh_degree,Dh_degree)), np.conj(Eh_list[ir])]])
                    new_rep_list.append(Uh)
                    uni_rep_list.append(Uh)
            for i in range(len(time_reversal)// 2):
                index_need = i + len(time_reversal)//2
                h_need = find_multiplier(anti_index, index_need, mul_table)
                U_anti = factor_table[anti_index, h_need] * U_a @ np.conj(uni_rep_list[h_need])
                new_rep_list.append(U_anti)
            return new_rep_list
        
        def get_Dh(replist, torsion, time_reversal, degree):
            assert torsion == 2 or torsion == 4
            Dh_list = []
            for it,tt in enumerate(time_reversal):
                if tt > 0:
                    Dh_list.append(replist[it][0:degree//2, 0:degree//2])
            Dh_list = solve_factor_unitary(Dh_list, degree//2)
            return Dh_list
        


        replist = self.correp_matrix[repnum]
        degree  = self.rep_degree[repnum]
        torsion = self.torsion[repnum]
        time_reversal = self.time_reversal
        factor_table = self.factor
        mul_table = self.mul_table
        if not self.antiunitary:
            new_rep_list = solve_factor_unitary(replist, degree)
            return new_rep_list

        if degree == 1:
            new_rep_list = []
            alpha = replist[len(time_reversal)//2]
            for itt, L_time in enumerate(time_reversal):
                if L_time > 0:
                    new_rep_list.append(replist[itt])
                else:
                    new_rep_list.append(replist[itt]/alpha)
            return new_rep_list
                    
        if torsion == 1:
            return solve_factor_torsion_1(replist, time_reversal, degree)

        Dh_list = get_Dh(replist, torsion, time_reversal, degree)

        if torsion == 2:
            return Dh_to_replist_torsion_2(Dh_list, degree//2, time_reversal, mul_table, factor_table)

        assert torsion == 4
        if degree == 2:
            new_rep_list = []
            uni_rep_list = []
            for irr, rep in enumerate(replist):
                if time_reversal[irr] > 0:
                    uni_rep_list.append(np.array([[rep[0,0],0],[0,rep[0,0]]]))
                    new_rep_list.append(np.array([[rep[0,0],0],[0,rep[0,0]]]))
            Dt0 = np.array([[0,-1],[1,0]])
            idt0 = len(time_reversal)//2
            for irrep, rep in enumerate(uni_rep_list):
                new_rep_list.append(mul_table[idt0, irrep] * Dt0 @ np.conj(rep))
            return new_rep_list
        
        if degree == 4:
            new_rep_list = []
            uni_rep_list = []
            for i in range(len(time_reversal)// 2):
                Uh = np.block([[Dh_list[i], np.zeros((2,2))], [np.zeros((2,2)), Dh_list[i]]])
                new_rep_list.append(Uh)
                uni_rep_list.append(Uh)
            find_K = False
            for i in range(len(time_reversal)// 2):
                ia = i + len(time_reversal)// 2
                index_aa = mul_table[ia, ia] - 1
                k_square = - factor_table[ia, ia] * Dh_list[index_aa]
                if norm(k_square - np.eye(2)) < 1e-3:
                    index_a = ia
                    K = np.eye(2)
                    find_K = True
                    break
                elif norm(k_square + np.eye(2)) < 1e-3:
                    index_a = ia
                    K = np.array([[0,-1],[1,0]])
                    find_K = True
                    break
            if not find_K:
                for i in range(len(time_reversal)// 2):
                    ia = i + len(time_reversal)// 2
                    index_aa = mul_table[ia, ia] - 1
                    k_square = - factor_table[ia, ia] * Dh_list[index_aa]
                    if is_diagonal_matrix(k_square):
                        ma = k_square[0, 0]
                        mb = k_square[1,1]
                        assert abs(ma - np.conj(mb))< 1e-3
                        index_a = ia
                        K = np.array([[0,ma],[1,0]])
                        find_K = True
                        break
            if not find_K:
                print('cant find K at torsion = 4')
                return replist
            anti_index = index_a
            U_a = np.block([[np.zeros((2,2)), -K], [K, np.zeros((2,2))]])
            for i in range(len(time_reversal)// 2):
                index_need = i + len(time_reversal)//2
                h_need = find_multiplier(anti_index, index_need, mul_table)
                U_anti = factor_table[anti_index, h_need] * U_a @ np.conj(uni_rep_list[h_need])
                new_rep_list.append(U_anti)
            return new_rep_list
        
        if degree == 6:
            new_rep_list = []
            uni_rep_list = []
            for i in range(len(time_reversal)// 2):
                Uh = np.block([[Dh_list[i], np.zeros((3,3))], [np.zeros((3,3)), Dh_list[i]]])
                new_rep_list.append(Uh)
                uni_rep_list.append(Uh)
            find_K = False
            for i in range(len(time_reversal)// 2):
                ia = i + len(time_reversal)// 2
                index_aa = mul_table[ia, ia] - 1
                k_square = - factor_table[ia, ia] * Dh_list[index_aa]
                if norm(k_square - np.eye(3)) < 1e-3:
                    index_a = ia
                    K = np.eye(3)
                    find_K = True
                    break
            if not find_K:
                return replist
            anti_index = index_a
            U_a = np.block([[np.zeros((3,3)), -K], [K, np.zeros((3,3))]])
            for i in range(len(time_reversal)// 2):
                index_need = i + len(time_reversal)//2
                h_need = find_multiplier(anti_index, index_need, mul_table)
                U_anti = factor_table[anti_index, h_need] * U_a @ np.conj(uni_rep_list[h_need])
                new_rep_list.append(U_anti)
            return new_rep_list

        
        if degree > 7:
            d_half = degree//2
            new_rep_list = []
            uni_rep_list = []
            for i in range(len(time_reversal)// 2):
                Uh = np.block([[Dh_list[i], np.zeros((degree//2,degree//2))], [np.zeros((degree//2,degree//2)), Dh_list[i]]])
                new_rep_list.append(Uh)
                uni_rep_list.append(Uh)
            find_K = False
            for i in range(len(time_reversal)// 2):
                ia = i + len(time_reversal)// 2
                index_aa = mul_table[ia, ia] - 1
                k_square = - factor_table[ia, ia] * Dh_list[index_aa]
                if norm(k_square - np.eye(d_half)) < 1e-3:
                    index_a = ia
                    K = np.eye(d_half)
                    find_K = True
                    break
            if not find_K:
                return replist
            anti_index = index_a
            U_a = np.block([[np.zeros((d_half,d_half)), -K], [K, np.zeros((d_half,d_half))]])
            for i in range(len(time_reversal)// 2):
                index_need = i + len(time_reversal)//2
                h_need = find_multiplier(anti_index, index_need, mul_table)
                U_anti = factor_table[anti_index, h_need] * U_a @ np.conj(uni_rep_list[h_need])
                new_rep_list.append(U_anti)
            return new_rep_list




            

        

    
    def cal_classes(self):
        def find_inversion(element, multable):
            row = multable[element]
            ind = np.argwhere(row == 1)
            assert len(ind) == 1
            return ind[0][0]
        def find_one_class(element, multable, time_reversal):
            degree = np.size(multable, 0)
            class1 = [element]
            for i in range(degree):
                element_inv = find_inversion(i, multable)
                if time_reversal[i] > 0:
                    mul1 = multable[element_inv][element] - 1
                    mul2 = multable[mul1][i] - 1
                else:
                    h_inv = find_inversion(element, multable)
                    mul1 = multable[element_inv][h_inv] - 1
                    mul2 = multable[mul1][i] - 1
                if mul2 not in class1:
                    class1.append(mul2)
            return class1
        def find_calsses(multable, time_reversal):
            def exit_class(element, class_list):
                for class1 in class_list:
                    if element in class1:
                        return True
                return False
            class_list = [[0]]
            degree = np.size(multable, 0)
            if -1 in time_reversal:
                uni_degree = degree//2
            else:
                uni_degree = degree
            for i in range(uni_degree):
                if not exit_class(i, class_list):
                    class_list.append(find_one_class(i, multable, time_reversal))
            d = 0
            for class1 in class_list:
                d = d + len(class1)
            assert abs(d  - uni_degree) < 1e-3
            return class_list
        mul_table = self.mul_table
        time_reversal = self.time_reversal
        classes = find_calsses(mul_table, time_reversal)
        self.classes = classes
        return classes


    def regular_subgroup(self):
        def check_subgroup(mul_table, checkarray):
            sub_multable = extract_submatrix(mul_table, checkarray)
            len1 = len(checkarray)
            len2 = np.size(mul_table, 0)
            qlen = len2/len1
            if abs(qlen - round(qlen)) > 1e-3:
                return False
            for row in sub_multable:
                for ele in row:
                    ele = ele -1
                    if ele not in checkarray:
                        return False
            return True
        def class2subgroup(classes, mul_table):
            subgroup = []
            len1 = np.size(mul_table, 0)
            num_classes = len(classes)
            num_loop = num_classes - 2
            not_special = True
            if len(classes) == len1//2:
                not_special = False
            while num_loop > 0:
                if not_special or num_loop == 1: 
                    sub_classes_list = list(combinations(classes[1:], num_loop))
                    for sub_classes in sub_classes_list:
                        sub_classes = combine_array(sub_classes)
                        sub_classes.append(0)
                        if check_subgroup(mul_table, sub_classes):
                            subgroup.append(sub_classes)
                num_loop = num_loop - 1
            return subgroup
        classes = self.cal_classes()
        mul_table = self.mul_table
        subgroups = class2subgroup(classes, mul_table)
        def sort_key(arr):
            return len(arr)
        sorted_list = sorted(subgroups, key=sort_key, reverse=True)
        sorted_list.append([0])
        self.subgroup = sorted_list
        return sorted_list



    
def load_little_group(ssgNum, kvec, need_beautify , group_type, ssg_dic):
    lg = LittleGroup(ssgNum, kvec, group_type, ssg_dic, need_beautify)
    lg.k_op()
    lg.get_regular_rep_list()
    if need_beautify:
        lg.cal_classes()
        lg.regular_subgroup()
    lg.get_irreducible_rep()
    return lg

class CustomEncoder(json.JSONEncoder):
    def default(self, obj):
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        elif isinstance(obj, complex):
            return {"real": obj.real, "imag": obj.imag}
        return super().default(obj)

def load_one_ssg_kvec(ssgnum, kvec, single, out ,fileType , optimize):
    if single == 1:
        sd = 'single'
    else:
        sd = 'double'
    from irssg import load_one_ssg
    a = load_one_ssg(ssgnum)
    print('k vector:', kvec)
    ssglg = load_little_group(ssgnum, kvec, optimize, sd, a)
    if fileType == 'json':
        with open("output.json", "w", encoding="utf-8") as file:
            json.dump(ssglg.to_dic_json(), file, cls=CustomEncoder, ensure_ascii=False, indent=4)
    if fileType == 'npy':
        np.save("output.npy", ssglg.to_dic_npy())
        
    for irotlg, rotlg in enumerate(ssglg.rotC):
        print(irotlg+1, ' th operation:  space rotation  spin rotation translation')
        print_mat(rotlg)
        print_mat(ssglg.spin[irotlg])
        print(ssglg.tauC[irotlg])
        
    rep_degree = ssglg.rep_degree
    rep_num = len(rep_degree)
    if out == 'rep_degree':
        print('repdgree is:')
        print(rep_degree)
    if out == 'character':
        print('representation characters:')
        for I in range(rep_num):
            print(f'{I+1}th:')
            print('torsion:', ssglg.torsion[I])
            ch = ssglg.linear_character[I]
            for ic, chh in enumerate(ch):
                real_part = f'{chh.real:+.5f}'
                imag_part = f'{chh.imag:+.5f}'
                if ic + 1 < 10:
                    print(f'{ic+1}  {real_part}{imag_part}*i')
                else:
                    print(f'{ic+1} {real_part}{imag_part}*i')
    if out == 'rep_matrix':
        print('representations:')
        for i in range(rep_num):
            print(i+1,'th:')
            print_matlist(ssglg.correp_matrix[i])
    return ssglg


def main():
    parser = argparse.ArgumentParser(description='SSG Representation Program')
    parser.add_argument('--ssgNum', type=str, required=True, help='SSG number')
    parser.add_argument('--kp', nargs=3, type=float, required=True, help='k-point coordinates as three floats', metavar=('kx', 'ky', 'kz'))
    parser.add_argument('--groupType', type=int, default=2, help='Group type: 1 for single group, 2 for double group (default: 2)')
    parser.add_argument('--out', type=str, default='character', help='Output type: character, rep_matrix, rep_degree (default: character)')
    parser.add_argument('--fileType', type=str, default=None, help="Output file type: 'json', 'npy', or None (default: None)")
    parser.add_argument('--optimize', type=bool, default=False, help="Optimize SSG representation matrices (default: False)")

    try:
        args = parser.parse_args()
        
        ssgNum = args.ssgNum
        kx, ky, kz = args.kp
        groupType = args.groupType
        out = args.out
        fileType = args.fileType
        optimize = args.optimize

        if groupType not in [1, 2]:
            raise ValueError('Group type must be 1 (single group) or 2 (double group).')

        if out not in ['character', 'rep_degree', 'rep_matrix']:
            raise ValueError("Output type must be one of 'character', 'rep_matrix', or 'rep_degree'.")

        if fileType not in [None, 'json', 'npy']:
            raise ValueError("File type must be one of 'json', 'npy', or None.")

        if not isinstance(optimize, bool):
            raise ValueError("Optimize must be a boolean value (True or False).")

        load_one_ssg_kvec(
            ssgNum,
            np.array([kx, ky, kz]),
            single=groupType,
            out=out,
            fileType=fileType,
            optimize=optimize
        )
    
    except ValueError as e:
        print(f"Input error: {e}")
        print("Use python SSGReps.py --help to see usage details.")
    except Exception as e:
        print(f"Unexpected error: {e}")
        print("Check your input and try again. Use python SSGReps.py --help for more information.")


if __name__ == '__main__':
    main()
