"""Determine the rank obstruction from closed prefixes, never a gap threshold."""
import numpy as np
from irssg.electron_filling import proof, spectrum
from irssg.invariant_span import profile

class Indeterminate(ValueError):
    """Cannot bound the cut by verified corepresentations, or filling is possible."""

def assess(rows, cut, levels, traces, unitary, anti, solve, tolerance, audit):
    # Leakage is a TOTAL lost projector weight, not lost weight per state.
    # Budget the same absolute trace error for rank loss and character residuals.
    dims = {r["label"]:int(r["dimension"]) for r in rows}
    if len(traces) < cut or cut <= 0 or len(levels)<len(traces):
        raise ValueError("Invalid prefix coverage")
    if not all(np.isfinite(x).all() for x in (levels,traces,unitary,anti)):
        raise ValueError("Nonfinite projection")
    if len(unitary)!=len(traces) or len(anti)!=len(traces):
        raise ValueError("Projection size mismatch")
    zero=np.zeros(traces.shape[1],complex)
    def trace(n):
        return traces[n-1] if n else zero
    def decomposition(vec, n):
        d=solve(rows,list(vec),tolerance=tolerance)
        if d["status"]=="matched" and sum(dims[label]*m for label,m in d["irrep_multiplicities"].items())!=n:
            raise ValueError("Dimension mismatch")
        return d
    def status(n):
        d=decomposition(trace(n),n)
        u=float(unitary[n-1]) if n else 0.
        a=float(anti[n-1]) if n else 0.
        ok=max(u,a)<=tolerance and d["status"]=="matched"
        return dict(count=n,U=u,A=a,residual=d["residual"],matched=d["status"]=="matched",closed=ok),d
    edge,occupied=status(cut)
    audit.update(cut=edge,loss_budget=tolerance,available=len(traces))
    # Do not choose an arbitrary subset of an exactly tied eigenspace.
    def separate(j):
        return j==0 or j==len(levels) or levels[j]!=levels[j-1]
    if edge["closed"] and separate(cut):
        audit["decision"]="closed_occupied"
        return occupied,None
    def nearest(indices,side):
        for j in indices:
            if not separate(j):
                continue
            if j and max(unitary[j-1],anti[j-1])>tolerance:
                continue
            s,d=status(j)
            if s["closed"]:
                audit[side]=s
                return j,d
        return None,None
    l,lower=nearest(range(cut-1,-1,-1),"lower")
    r,upper=nearest(range(cut+1,len(traces)+1),"upper")
    if l is None or r is None:
        audit["decision"]="missing_closed_bound"
        raise Indeterminate("No closed prefix on both sides of NELECT in available wavefunctions")
    # The trace on the quotient V_r/V_l is the difference of the two traces.
    candidate=decomposition(trace(r)-trace(l),r-l)
    audit.update(block_residual=candidate["residual"],start=l+1,end=r,
                 span_eV=float(levels[r-1]-levels[l]))
    mult=candidate["irrep_multiplicities"]
    if candidate["status"]!="matched" or any(
        lower["irrep_multiplicities"].get(t,0)+mult.get(t,0)!=upper["irrep_multiplicities"].get(t,0)
        for t in dims):
        audit["decision"]="unverified_quotient"
        raise Indeterminate("Boundary quotient failed integer decomposition or additivity")
    test=proof(mult,{t:dims[t] for t in mult},l+1,r,cut)
    audit["proof"]=test
    if test["attainable"]:
        audit["decision"]="fillable_not_resolved"
        raise Indeterminate("A complete subrepresentation can fill NELECT; occupied states not resolved")
    if edge["closed"]:
        raise ValueError("Closed occupied prefix contradicts rank obstruction")
    audit["decision"]="obstructed"
    return candidate,test

def resolve_point(rows, block, info, eig, folder, operation_file, cut, tolerance, solve,
                  direct, attempts, context, error_class):
    count,raw=spectrum(info,block,eig)
    levels=np.sort(raw,kind="stable")
    if count!=cut or count<=0:
        raise ValueError("NELECT rank mismatch")
    bands=block["bands"]
    gap=float(levels[cut]-levels[cut-1]) if cut<len(levels) else None
    crossing=any(t["first_rank"]<=cut<t["last_rank"] for t in bands)
    if not crossing and gap!=0.:
        # Never infer a boundary representation from a trace that includes empty states.
        trial=direct(rows,bands,tolerance=tolerance,occupied_band_max=cut,window=None,
                     energy_tolerance=0.)
        if not trial[3]:
            return trial
    audit=dict(context,method="wavefunction_flag",gap_eV=gap)
    if attempts is not None:
        attempts.append(audit)
    try:
        # For an unresolved cut use the measured wavefunctions. Do not stop at the
        # first *integer trace*: its subspace may fail antiunitary closure.
        # First probe enough states to close any single irrep at the cut.
        # This is only an allocation hint; if insufficient, scan all states.
        ranks=min(len(levels),cut+max(int(row["dimension"]) for row in rows))
        measured_bound=max((t["last_rank"] for t in bands if t["first_rank"]<=cut),default=cut)
        if crossing and measured_bound>cut:
            ranks=measured_bound
        while ranks<len(levels) and levels[ranks]==levels[ranks-1]:
            ranks+=1
        while True:
            c,u,a,binding=profile(folder,operation_file,block,eig,ranks)
            audit["wave"]=binding
            try:
                dec,test=assess(rows,cut,levels,c,u,a,solve,tolerance,audit)
                break
            except Indeterminate:
                if ranks==len(levels) or audit.get("decision")!="missing_closed_bound":
                    raise
                ranks=len(levels)
        if test is None:
            record=dict(dec,band_start=1,band_end=cut,merge_strategy="closed_occupied_wavefunction",
                        aggregation_status="used_for_topology")
            return [],[record],dec["irrep_multiplicities"],[]
        witness=dict(dec,band_start=test["start"],band_end=test["end"],
                     completion_band_start=test["start"],completion_band_end=test["end"],
                     occupied_band_max=cut,semimetal_cutoff=True,validation_status="no_complete_subrepresentation_at_filling",
                     status="nelect_cutoff_incompatible_coreps",decomposition_status="matched",
                     boundary_gap_eV=gap,filling_proof=test,closure={k:audit[k] for k in ("lower","cut","upper","loss_budget")})
        return [],[witness],{},[witness]
    except (Indeterminate,FileNotFoundError) as exc:
        audit["reason"]=str(exc)
        audit.setdefault("decision","missing_wavefunction")
        raise error_class(str(exc)) from exc
