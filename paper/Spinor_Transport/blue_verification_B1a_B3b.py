"""Independent re-derivation of Blue's five claims (B1a-B3b), run before
concession, 2026-08-21 (ruling d0cb3265). Prints PASS/FAIL per claim."""
import numpy as np
rng=np.random.default_rng(2)
s=[np.array([[0,1],[1,0]],dtype=complex),np.array([[0,-1j],[1j,0]],dtype=complex),np.array([[1,0],[0,-1]],dtype=complex)]
I2=np.eye(2,dtype=complex); eps=np.array([[0,1],[-1,0]],dtype=complex)
def conjs(x): return 1j*s[1]@x.conj()
def R(p): return np.column_stack([p,-conjs(p)])
def g(ph,ps): return ps[:,None]@ph.conj()[None,:] + conjs(ps)[:,None]@conjs(ph).conj()[None,:]
def sp(t,p,gm): return np.exp(1j*gm)*np.array([np.exp(-1j*p/2)*np.cos(t/2),np.exp(1j*p/2)*np.sin(t/2)])
ok=all(np.allclose(g(a,b),R(b)@R(a).conj().T,atol=1e-12)
       for a,b in [(sp(*rng.uniform(0,3,3)),sp(*rng.uniform(0,3,3))) for _ in range(200)])
print("B1a g = R(psi)R(phi)^dag:",ok)
th0=1.1; N=3200
ps=[sp(th0,2*np.pi*k/N,0.0) for k in range(N)]
U=I2.copy()
for k in range(N): U=g(ps[k],ps[(k+1)%N])@U
print(f"B1b closed decorated chain N={N}: ||U-I|| = {np.linalg.norm(U-I2):.2e}")
lift=[ps[0]]
for k in range(1,N+1):
    q=ps[k%N]; ov=np.vdot(lift[-1],q); lift.append(q*np.exp(-1j*np.angle(ov)))
Phi=np.angle(np.vdot(ps[0],lift[-1]))
U=I2.copy()
for k in range(N): U=g(lift[k],lift[k+1])@U
n=np.real(np.array([ps[0].conj()@(m@ps[0]) for m in s]))
Ue=np.cos(Phi)*I2+1j*np.sin(Phi)*sum(n[j]*s[j] for j in range(3))
hol=np.angle(np.prod([np.vdot(ps[k],ps[(k+1)%N]) for k in range(N)]))
Om=2*np.pi*(1-np.cos(th0))
print(f"B1c SIGNED: Phi_lift={Phi:+.6f}, overlap={hol:+.6f}, Omega/2={Om/2:+.6f}; "
      f"lift=-Om/2: {abs(np.angle(np.exp(1j*(Phi+Om/2))))<1e-5}; "
      f"inverse identity: {abs(np.angle(np.exp(1j*(Phi+hol))))<1e-9}; "
      f"U=exp(iPhi_lift n.s): {np.allclose(U,Ue,atol=1e-9)}")
okd=True
for _ in range(200):
    p=sp(*rng.uniform(0.1,3,3)); dp=(rng.standard_normal(2)+1j*rng.standard_normal(2))*1e-6
    nv=np.real(np.array([p.conj()@(m@p) for m in s]))
    om=np.array([np.imag(p.conj()@(m@dp)) for m in s])
    okd &= abs(nv@om-np.imag(p.conj()@dp))<1e-14
print("B1d n.omega = Im<psi|dpsi>:",okd)
G0=np.block([[np.zeros((2,2)),I2],[I2,np.zeros((2,2))]]); G5=np.diag([-1,-1,1,1]).astype(complex)
G=[G0]+[np.block([[np.zeros((2,2)),m],[-m,np.zeros((2,2))]]) for m in s]
xi=np.array([1,0],dtype=complex); chi=conjs(xi)
Psi=np.concatenate([xi,chi]); Pb=Psi.conj()@G0
j=np.real(np.array([Pb@(G[m]@Psi) for m in range(4)]))
print(f"B2  zeta=xi: chi nonzero {np.linalg.norm(chi)>0.5}, j={np.round(j,1)}, j.j={j[0]**2-j[1]**2-j[2]**2-j[3]**2:.1e}")
chi2=conjs(2*xi); Psi2=np.concatenate([xi,chi2]); Pb2=Psi2.conj()@G0
S=np.real(Pb2@Psi2); P=np.real(Pb2@(1j*G5@Psi2))
j5=np.real(np.array([Pb2@(G[m]@G5@Psi2) for m in range(4)]))
M=np.array([[np.real(Pb2@(0.5j*(G[a]@G[b]-G[b]@G[a])@Psi2)) for b in range(4)] for a in range(4)])
print(f"B3  c=2: S={S:.0e} P={P:.0e} j5={np.round(j5,1)} ||M||={np.linalg.norm(M):.1f} -> flag-dipole")
de=0.7; chd=np.exp(1j*de)*chi2; zd=-conjs(chd); xd=np.exp(1j*de)*xi
c=(zd@xd.conj())/(xd@xd.conj())
print(f"B3b Dirac phase: |c| = {abs(c):.6f} (invariant, = 2)")
