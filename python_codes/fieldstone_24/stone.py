import numpy as np
import sys as sys
import os 
import time as clock 
import scipy.sparse as sps
from scipy.sparse import csr_matrix,lil_matrix

###############################################################################

formulation='ALA'

###############################################################################

order=2

def basis_functions_V(r,s,order):
    if order==1:
       N0=0.25*(1.-r)*(1.-s)
       N1=0.25*(1.+r)*(1.-s)
       N2=0.25*(1.+r)*(1.+s)
       N3=0.25*(1.-r)*(1.+s)
       return np.array([N0,N1,N2,N3],dtype=np.float64)
    if order==2:
       N0= 0.5*r*(r-1.) * 0.5*s*(s-1.)
       N1= 0.5*r*(r+1.) * 0.5*s*(s-1.)
       N2= 0.5*r*(r+1.) * 0.5*s*(s+1.)
       N3= 0.5*r*(r-1.) * 0.5*s*(s+1.)
       N4=    (1.-r**2) * 0.5*s*(s-1.)
       N5= 0.5*r*(r+1.) *    (1.-s**2)
       N6=    (1.-r**2) * 0.5*s*(s+1.)
       N7= 0.5*r*(r-1.) *    (1.-s**2)
       N8=    (1.-r**2) *    (1.-s**2)
       return np.array([N0,N1,N2,N3,N4,N5,N6,N7,N8],dtype=np.float64)
   
def basis_functions_V_dr(r,s,order):
    if order==1:
       dNdr0=-0.25*(1.-s)
       dNdr1=+0.25*(1.-s)
       dNdr2=+0.25*(1.+s)
       dNdr3=-0.25*(1.+s)
       return np.array([dNdr0,dNdr1,dNdr2,dNdr3],dtype=np.float64)
    if order==2:
       dNdr0= 0.5*(2.*r-1.) * 0.5*s*(s-1)
       dNdr1= 0.5*(2.*r+1.) * 0.5*s*(s-1)
       dNdr2= 0.5*(2.*r+1.) * 0.5*s*(s+1)
       dNdr3= 0.5*(2.*r-1.) * 0.5*s*(s+1)
       dNdr4=       (-2.*r) * 0.5*s*(s-1)
       dNdr5= 0.5*(2.*r+1.) *   (1.-s**2)
       dNdr6=       (-2.*r) * 0.5*s*(s+1)
       dNdr7= 0.5*(2.*r-1.) *   (1.-s**2)
       dNdr8=       (-2.*r) *   (1.-s**2)
       return np.array([dNdr0,dNdr1,dNdr2,dNdr3,dNdr4,\
                        dNdr5,dNdr6,dNdr7,dNdr8],dtype=np.float64)

def basis_functions_V_ds(r,s,order):
    if order==1:
       dNds0=-0.25*(1.-r)
       dNds1=-0.25*(1.+r)
       dNds2=+0.25*(1.+r)
       dNds3=+0.25*(1.-r)
       return np.array([dNds0,dNds1,dNds2,dNds3],dtype=np.float64)
    if order==2:
       dNds0= 0.5*r*(r-1.) * 0.5*(2.*s-1.)
       dNds1= 0.5*r*(r+1.) * 0.5*(2.*s-1.)
       dNds2= 0.5*r*(r+1.) * 0.5*(2.*s+1.)
       dNds3= 0.5*r*(r-1.) * 0.5*(2.*s+1.)
       dNds4=    (1.-r**2) * 0.5*(2.*s-1.)
       dNds5= 0.5*r*(r+1.) *       (-2.*s)
       dNds6=    (1.-r**2) * 0.5*(2.*s+1.)
       dNds7= 0.5*r*(r-1.) *       (-2.*s)
       dNds8=    (1.-r**2) *       (-2.*s)
       return np.array([dNds0,dNds1,dNds2,dNds3,dNds4,\
                        dNds5,dNds6,dNds7,dNds8],dtype=np.float64)

def basis_functions_P(r,s,order):
    if order==1:
       N0=1
       return np.array([N0],dtype=np.float64)
    if order==2:
       N0=0.25*(1-r)*(1-s)
       N1=0.25*(1+r)*(1-s)
       N2=0.25*(1+r)*(1+s)
       N3=0.25*(1-r)*(1+s)
       return np.array([N0,N1,N2,N3],dtype=np.float64)

###############################################################################
# Adams-Williamson reference state
###############################################################################

def rho_bar(rho0,alpha0,g0,gamma0,hcapa0,y,Ly):
    l0=gamma0*hcapa0/alpha0/g0
    return rho0*np.exp((Ly-y)/l0)

def T_bar(Tsurf,alpha0,g0,hcapa0,y,Ly):
    return Tsurf*np.exp(alpha0*g0/hcapa0*(Ly-y))

def p_bar(rho0,alpha0,g0,gamma0,hcapa0,y,Ly):
    l0=gamma0*hcapa0/alpha0/g0
    return rho0*g0*l0*(np.exp((Ly-y)/l0)-1)

###############################################################################

def density(T,p,y):

    if formulation=='BA' or formulation=='EBA': # use_BA or use_EBA:
       dens=rho0*(1-alpha0*(T-T0))

    if formulation=='TALA': #use_TALA:
       rhobar=rho_bar(rho0,alpha0,g0,gamma0,hcapa0,y,Ly)
       Tbar=T_bar(Tsurf,alpha0,g0,hcapa0,y,Ly)
       dens=rhobar*(1-alpha0*(T-Tbar))

    if formulation=='ALA': # use_ALA:
       rhobar=rho_bar(rho0,alpha0,g0,gamma0,hcapa0,y,Ly)
       Tbar=T_bar(Tsurf,alpha0,g0,hcapa0,y,Ly)
       pbar=p_bar(rho0,alpha0,g0,gamma0,hcapa0,y,Ly)
       dens=rhobar*(1-alpha0*(T-Tbar)+betaP*(p-pbar))

    return dens

###############################################################################

cm=0.01
year=365.25*3600*24
cm_per_year=cm/year
eps=1.e-10
sqrt3=np.sqrt(3.)
TKelvin=273.15
MPa=1e6

print("*******************************")
print("********** stone 024 **********")
print("*******************************")

if order==1: m_V=4 # number of V-nodes making up an element
if order==2: m_V=9 # number of V-nodes making up an element
if order==1: m_P=1 # number of P-nodes making up an element
if order==2: m_P=4 # number of P-nodes making up an element

ndof_V=2           # number of velocity degrees of freedom per node

# allowing for argument parsing through command line
if int(len(sys.argv) == 6):
   nelx   = int(sys.argv[1])
   nely   = int(sys.argv[2])
   visu   = int(sys.argv[3])
   hcapa0 = float(sys.argv[4])
   eta0   = float(sys.argv[5])
else:
   nelx = 12
   nely = nelx
   visu = 0
   hcapa0=1250.   #  Di=0.25 
   #hcapa0=625.   #  Di=0.5 
   #hcapa0=312.5. #  Di=1.0 
   eta0=3.75e23   #  Ra=1e4
   #eta0=3.75e22  #  Ra=1e5
   #eta0=3.75e21  #  Ra=1e6
   

nel=nelx*nely                       # number of elements, total
nnx=order*nelx+1                    # number of nodes, x direction
nny=order*nely+1                    # number of nodes, y direction
nn_V=nnx*nny                        # number of V-nodes
if order==1: nn_P=nelx*nely         # number of P-nodes
if order==2: nn_P=(nelx+1)*(nely+1) # number of P-nodes
Nfem_V=nn_V*ndof_V                  # number of velocity dofs
Nfem_P=nn_P                         # number of pressure dofs
Nfem=Nfem_V+Nfem_P                  # total number of dofs
Nfem_T=nn_V                         # number of T dofs

Lx=1000e3
Ly=1000e3

rho0=4000                # reference density
alpha0=3.125e-5          # thermal expansion
kappa=1e-6               # heat diffusivity
hcond0=kappa*rho0*hcapa0 # thermal conductivity
hprod=0                  # heat production coeff
g0=10                    # gravity magnitude
T0=TKelvin               # reference temperature
Delta_Temp=3000          # temperature difference 
Ttop=TKelvin             # reference temperature
gamma0=1                 # Gruneisen parameter
Tsurf=1400+TKelvin       # adiab surf temp anchor

tol_ss=1e-8 # steady state tolerance

Di = alpha0 * g0 * Ly / hcapa0
Ra = alpha0 * rho0 * g0 * ( Ly**3 ) * Delta_Temp / kappa / eta0

reftime=rho0*hcapa0*Ly**2/hcond0
refvel=Ly/reftime
refTemp=Delta_Temp
refPress=eta0*hcond0/rho0/hcapa0/Ly**2

l0=1./(alpha0*g0/gamma0/hcapa0)

K_T=gamma0*rho0*hcapa0/alpha0 # isothermal compressibility
betaP=1./K_T                  # isothermal incompressibility (Pa^-1) 

print("Ra %e " % Ra)
print("Di %e " % Di)
print("kappa %e " % kappa)
print("alpha0 %e " % alpha0)
print("rho0 %e " % rho0)
print("hcond0 %e " % hcond0)
print("eta0 %e " %  eta0)
print("l0 %.4e" % l0)
print("K_T %.4e" % K_T)
print("betaP %.4e" % betaP)
print('formulation=',formulation)
#print('use_BA=',use_BA)
#print('use_EBA=',use_EBA)
#print('use_TALA=',use_TALA)
#print('use_ALA=',use_ALA)
print("-------------------------------")
print("reftime %e " %  reftime)
print("refvel %e " %  refvel)
print("refPress %e " %  refPress)

CFL_nb=0.75

nstep=10000

pnormalise=True
pnormalise_type='surface'

debug=False

hx=Lx/nelx
hy=Ly/nely

foldername=formulation+'_Ra'+str(int(Ra))+'_Di'+str(int(Di*100))+'_nelx'+str(nelx)+'/'
try:
   os.mkdir(foldername)
except OSError as e:
    print("Error:", e)

print(foldername)

###############################################################################

if order==1: nq_per_dim=2
if order==2: nq_per_dim=3

if nq_per_dim==2:
   qcoords=[-1/np.sqrt(3.),1/np.sqrt(3.)]
   qweights=[1.,1.]

if nq_per_dim==3:
   qcoords=[-np.sqrt(3./5.),0.,np.sqrt(3./5.)]
   qweights=[5./9.,8./9.,5./9.]

if nq_per_dim==4:
   qc4a=np.sqrt(3./7.+2./7.*np.sqrt(6./5.))
   qc4b=np.sqrt(3./7.-2./7.*np.sqrt(6./5.))
   qw4a=(18-np.sqrt(30.))/36.
   qw4b=(18+np.sqrt(30.))/36.
   qcoords=[-qc4a,-qc4b,qc4b,qc4a]
   qweights=[qw4a,qw4b,qw4b,qw4a]

###############################################################################

print("-------------------------------")
print('order=',order)
print('nelx=',nelx)
print('nely=',nely)
print('nel=',nel)
print('nnx=',nnx)
print('nny=',nny)
print('nn_V=',nn_V)
print('nn_P=',nn_P)
print('Nfem_V=',Nfem_V)
print('Nfem_P=',Nfem_P)
print('hx=',hx)
print('hy=',hy)
print("*******************************")

###############################################################################

model_time=np.zeros(nstep,dtype=np.float64) 
vrms=np.zeros(nstep,dtype=np.float64) 
Nu=np.zeros(nstep,dtype=np.float64)
Tavrg=np.zeros(nstep,dtype=np.float64)
u_stats=np.zeros((nstep,2),dtype=np.float64)
v_stats=np.zeros((nstep,2),dtype=np.float64)
T_stats=np.zeros((nstep,2),dtype=np.float64)
mass=np.zeros(nstep,dtype=np.float64)
visc_diss=np.zeros(nstep,dtype=np.float64)
work_grav=np.zeros(nstep,dtype=np.float64)
EK=np.zeros(nstep,dtype=np.float64)
EG=np.zeros(nstep,dtype=np.float64)
ET=np.zeros(nstep,dtype=np.float64)
dt_stats=np.zeros(nstep,dtype=np.float64)
heatflux_boundary=np.zeros((nstep,5),dtype=np.float64)
adiab_heating=np.zeros(nstep,dtype=np.float64)
vsurf=np.zeros(nstep,dtype=np.float64)
vsurfmax=np.zeros(nstep,dtype=np.float64)

###############################################################################
#@@ velocity & pressure grid point setup
###############################################################################
start=clock.time()

x_V=np.zeros(nn_V,dtype=np.float64)  # x coordinates
y_V=np.zeros(nn_V,dtype=np.float64)  # y coordinates

counter=0
for j in range(0,nny):
    for i in range(0,nnx):
        x_V[counter]=i*hx/order
        y_V[counter]=j*hy/order
        counter+=1

x_P=np.zeros(nn_P,dtype=np.float64)  # x coordinates
y_P=np.zeros(nn_P,dtype=np.float64)  # y coordinates

if order==1:
   counter = 0
   for j in range(0,nely):
       for i in range(0,nelx):
           x_P[counter]=(i+0.5)*hx
           y_P[counter]=(j+0.5)*hx
           counter+=1

if order==2:
   counter = 0
   for j in range(0,nely+1):
       for i in range(0,nelx+1):
           x_P[counter]=i*hx
           y_P[counter]=j*hy
           counter+=1

if debug: np.savetxt('grid_V.ascii',np.array([x_V,y_V]).T,header='# x,y')
if debug: np.savetxt('grid_P.ascii',np.array([x_P,y_P]).T,header='# x,y')

print("mesh setup: %.3f s" % (clock.time()-start))

###############################################################################
#@@ build connectivity for V & P meshes
###############################################################################
start=clock.time()

icon_V=np.zeros((m_V,nel),dtype=np.int32)
icon_P=np.zeros((m_P,nel),dtype=np.int32)

if order==1:
   counter=0
   for j in range(0,nely):
       for i in range(0,nelx):
           icon_V[0,counter]=i+j*(nelx+1)
           icon_V[1,counter]=i+1+j*(nelx+1)
           icon_V[2,counter]=i+1+(j+1)*(nelx+1)
           icon_V[3,counter]=i+(j+1)*(nelx+1)
           icon_P[0,counter]=counter
           counter += 1

if order==2:
   counter=0
   for j in range(0,nely):
       for i in range(0,nelx):
           icon_V[0,counter]=(i)*2+1+(j)*2*nnx -1
           icon_V[1,counter]=(i)*2+3+(j)*2*nnx -1
           icon_V[2,counter]=(i)*2+3+(j)*2*nnx+nnx*2 -1
           icon_V[3,counter]=(i)*2+1+(j)*2*nnx+nnx*2 -1
           icon_V[4,counter]=(i)*2+2+(j)*2*nnx -1
           icon_V[5,counter]=(i)*2+3+(j)*2*nnx+nnx -1
           icon_V[6,counter]=(i)*2+2+(j)*2*nnx+nnx*2 -1
           icon_V[7,counter]=(i)*2+1+(j)*2*nnx+nnx -1
           icon_V[8,counter]=(i)*2+2+(j)*2*nnx+nnx -1
           icon_P[0,counter]=i+j*(nelx+1)
           icon_P[1,counter]=i+1+j*(nelx+1)
           icon_P[2,counter]=i+1+(j+1)*(nelx+1)
           icon_P[3,counter]=i+(j+1)*(nelx+1)
           counter+=1
       #end for
   #end for

print("setup: connectivity: %.3f s" % (clock.time()-start))

###############################################################################
#@@ define boundary conditions for velocity (free slip) and temperature
###############################################################################
start=clock.time()

bc_fix_V=np.zeros(Nfem_V,dtype=bool)  # boundary condition, yes/no
bc_val_V=np.zeros(Nfem_V,dtype=np.float64)  # boundary condition, value

for i in range(0,nn_V):
    if x_V[i]/Lx<eps:
       bc_fix_V[i*ndof_V  ] = True ; bc_val_V[i*ndof_V  ] = 0
    if x_V[i]/Lx>1-eps:
       bc_fix_V[i*ndof_V  ] = True ; bc_val_V[i*ndof_V  ] = 0
    if y_V[i]/Ly<eps:
       bc_fix_V[i*ndof_V+1] = True ; bc_val_V[i*ndof_V+1] = 0
    if y_V[i]/Ly>1-eps:
       bc_fix_V[i*ndof_V+1] = True ; bc_val_V[i*ndof_V+1] = 0

bc_fix_T=np.zeros(Nfem_T,dtype=bool) # boundary condition, yes/no
bc_val_T=np.zeros(Nfem_T,dtype=np.float64)  # boundary condition, value

for i in range(0,nn_V):
    if y_V[i]/Ly>1-eps:
       bc_fix_T[i] = True ; bc_val_T[i] = Ttop
    if y_V[i]/Ly<eps:
       bc_fix_T[i] = True ; bc_val_T[i] = Delta_Temp+Ttop

print("define boundary conditions: %.3f s" % (clock.time()-start))

###############################################################################
#@@ compute ref density, temperature and pressure on nodes
###############################################################################

nodal_rho_bar=np.zeros(nn_V,dtype=np.float64)
nodal_T_bar=np.zeros(nn_V,dtype=np.float64)
nodal_p_bar=np.zeros(nn_V,dtype=np.float64)

if formulation=='BA' or formulation=='EBA': #use_BA or use_EBA:
   for i in range(0,nn_V):
       nodal_rho_bar[i]=rho0
       nodal_T_bar[i]=T0
       nodal_p_bar[i]=rho0*g0*(Ly-y_V[i])

if formulation=='ALA' or formulation=='TALA': # use Adams-Williamson
   for i in range(0,nn_V):
       nodal_rho_bar[i]=rho_bar(rho0,alpha0,g0,gamma0,hcapa0,y_V[i],Ly)
       nodal_T_bar[i]=T_bar(Tsurf,alpha0,g0,hcapa0,y_V[i],Ly)
       nodal_p_bar[i]=p_bar(rho0,alpha0,g0,gamma0,hcapa0,y_V[i],Ly)

print("     -> rho_bar (m,M) %.5e %.5e " %(np.min(nodal_rho_bar),np.max(nodal_rho_bar)))
print("     -> T_bar   (m,M) %.5e %.5e " %(np.min(nodal_T_bar),np.max(nodal_T_bar)))
print("     -> p_bar   (m,M) %.5e %.5e " %(np.min(nodal_p_bar),np.max(nodal_p_bar)))

###############################################################################
#@@ initialise pressure field
###############################################################################
start=clock.time()

p=np.zeros(nn_P,dtype=np.float64)
q=np.zeros(nn_V,dtype=np.float64)
q_prev=np.zeros(nn_V,dtype=np.float64)  
dqdt=np.zeros(nn_V,dtype=np.float64)

q[:]=nodal_p_bar[:]
q_prev[:]=q[:]

for iel in range(0,nel):
    p[icon_P[0,iel]]=nodal_p_bar[icon_V[0,iel]]
    p[icon_P[1,iel]]=nodal_p_bar[icon_V[1,iel]]
    p[icon_P[2,iel]]=nodal_p_bar[icon_V[2,iel]]
    p[icon_P[3,iel]]=nodal_p_bar[icon_V[3,iel]]

print("compute p: %.3f s" % (clock.time()-start))

###############################################################################
#@@ initial temperature 
###############################################################################
start=clock.time()

T=np.zeros(nn_V,dtype=np.float64)
T_prev=np.zeros(nn_V,dtype=np.float64)

if formulation=='BA' or formulation=='EBA': 
   for i in range(0,nn_V):
       T[i]=Ttop+((Ly-y_V[i])/Ly \
           -0.01*np.cos(np.pi*x_V[i]/Lx)*np.sin(np.pi*y_V[i]/Ly))*Delta_Temp

if formulation=='ALA' or formulation=='TALA': 
   for i in range(0,nn_V):
       T[i]=T_bar(Tsurf,alpha0,g0,hcapa0,y_V[i],Ly) \
           -0.01*np.cos(np.pi*x_V[i]/Lx)*np.sin(np.pi*y_V[i]/Ly)*Delta_Temp

T_prev[:]=T[:]

print("initial temperature: %.3f s" % (clock.time()-start))

###############################################################################
#@@ compute nodal density 
###############################################################################
start=clock.time()

rho=np.zeros(nn_V,dtype=np.float64)
rho_prev=np.zeros(nn_V,dtype=np.float64)
drhodt=np.zeros(nn_V,dtype=np.float64)

for i in range(0,nn_V):
    rho[i]=density(T[i],q[i],y_V[i])

rho_prev[:]=rho[:]

print("compute density: %.3f s" % (clock.time()-start))

###############################################################################
#@@ check basis fcts/mesh by calculating areas
###############################################################################
start=clock.time()

jcb=np.zeros((2,2),dtype=np.float64)
jcbi=np.zeros((2,2),dtype=np.float64)
area=np.zeros(nel,dtype=np.float64) 

for iel in range(0,nel):
    for iq in range(0,nq_per_dim):
        for jq in range(0,nq_per_dim):
            rq=qcoords[iq]
            sq=qcoords[jq]
            weightq=qweights[iq]*qweights[jq]
            N_V=basis_functions_V(rq,sq,order)
            dNdr_V=basis_functions_V_dr(rq,sq,order)
            dNds_V=basis_functions_V_ds(rq,sq,order)
            jcb[0,0]=np.dot(dNdr_V,x_V[icon_V[:,iel]])
            jcb[0,1]=np.dot(dNdr_V,y_V[icon_V[:,iel]])
            jcb[1,0]=np.dot(dNds_V,x_V[icon_V[:,iel]])
            jcb[1,1]=np.dot(dNds_V,y_V[icon_V[:,iel]])
            jcbi=np.linalg.inv(jcb)
            JxWq=np.linalg.det(jcb)*weightq
            area[iel]+=JxWq
        #end for
    #end for
#end for
               
jcbi[0,0]=2/hx
jcbi[1,1]=2/hy
jcob=hx*hy/4 
print('     -> jcob=',jcob)

print('     -> total area/Lx/Ly=',(np.sum(area)/Lx/Ly))

print("compute areas: %.3f s" % (clock.time()-start))

################################################################################################
################################################################################################
#@@ --- TIME STEPPING ---
################################################################################################
################################################################################################

conv_file=open(foldername+'convergence.ascii',"w")

for istep in range(0,nstep):
    print("----------------------------------")
    print("istep= ", istep)
    print("----------------------------------")

    ###########################################################################
    # @@ build Stokes (V,P) FE matrix
    # [ K   G+W][u]=[f]
    # [GT+Z 0  ][p] [h]
    ###########################################################################
    start=clock.time()

    if pnormalise and order==1:
       A_fem=lil_matrix((Nfem+1,Nfem+1),dtype=np.float64)
       b_fem=np.zeros(Nfem+1,dtype=np.float64)
    else:
       A_fem=lil_matrix((Nfem,Nfem),dtype=np.float64)
       b_fem=np.zeros(Nfem,dtype=np.float64)
    N_mat=np.zeros((3,m_P),dtype=np.float64)
    B=np.zeros((3,ndof_V*m_V),dtype=np.float64)
    C=np.array([[4/3,-2/3,0],[-2/3,4/3,0],[0,0,1]],dtype=np.float64) 

    for iel in range(0,nel):

        K_el=np.zeros((m_V*ndof_V,m_V*ndof_V),dtype=np.float64)
        G_el=np.zeros((m_V*ndof_V,m_P),dtype=np.float64) 
        Z_el=np.zeros((m_P,m_V*ndof_V),dtype=np.float64)
        W_el=np.zeros((m_V*ndof_V,m_P),dtype=np.float64)
        f_el=np.zeros((m_V*ndof_V),dtype=np.float64)
        h_el=np.zeros((m_P),dtype=np.float64)

        for iq in range(0,nq_per_dim):
            for jq in range(0,nq_per_dim):
                rq=qcoords[iq]
                sq=qcoords[jq]
                weightq=qweights[iq]*qweights[jq]
                N_V=basis_functions_V(rq,sq,order)
                N_P=basis_functions_P(rq,sq,order)
                dNdr_V=basis_functions_V_dr(rq,sq,order)
                dNds_V=basis_functions_V_ds(rq,sq,order)
                #jcb[0,0]=np.dot(dNdr_V,x_V[icon_V[:,iel]])
                #jcb[0,1]=np.dot(dNdr_V,y_V[icon_V[:,iel]])
                #jcb[1,0]=np.dot(dNds_V,x_V[icon_V[:,iel]])
                #jcb[1,1]=np.dot(dNds_V,y_V[icon_V[:,iel]])
                #jcbi=np.linalg.inv(jcb)
                #JxWq=np.linalg.det(jcb)*weightq
                JxWq=jcob*weightq
                dNdx_V=jcbi[0,0]*dNdr_V+jcbi[0,1]*dNds_V
                dNdy_V=jcbi[1,0]*dNdr_V+jcbi[1,1]*dNds_V

                yq=np.dot(N_V,y_V[icon_V[:,iel]])
                Tq=np.dot(N_V,T[icon_V[:,iel]])
                pq=np.dot(N_P,p[icon_P[:,iel]])
                rhoq=density(Tq,pq,yq)

                for i in range(0,m_V):
                    B[0:3,2*i:2*i+2]=[[dNdx_V[i],0.      ],
                                      [0.       ,dNdy_V[i]],
                                      [dNdy_V[i],dNdx_V[i]]]

                K_el+=B.T.dot(C.dot(B))*eta0*JxWq

                N_mat[0,:]=N_P[:]
                N_mat[1,:]=N_P[:]

                G_el-=B.T.dot(N_mat)*JxWq 

                if formulation=='ALA' or formulation=='TALA': # building matrix Z with rho_bar!
                   rhobarq=rho_bar(rho0,alpha0,g0,gamma0,hcapa0,yq,Ly)
                   drhobardxq=np.dot(dNdx_V,nodal_rho_bar[icon_V[:,iel]]) 
                   drhobardyq=np.dot(dNdy_V,nodal_rho_bar[icon_V[:,iel]])
                   for i in range(0,m_V):
                       for j in range(0,m_P):
                           Z_el[j,ndof_V*i  ]-=N_P[j]*N_V[i]*drhobardxq/rhobarq *JxWq 
                           Z_el[j,ndof_V*i+1]-=N_P[j]*N_V[i]*drhobardyq/rhobarq *JxWq 

                for i in range(0,m_V):
                    f_el[ndof_V*i+1]-=N_V[i]*rhoq*g0*JxWq

            # end jq
        # end iq

        G_el*=eta0/Ly
        Z_el*=eta0/Ly

        # impose b.c. 
        for k1 in range(0,m_V):
            for i1 in range(0,ndof_V):
                ikk=ndof_V*k1          +i1
                m1 =ndof_V*icon_V[k1,iel]+i1
                if bc_fix_V[m1]:
                   K_ref=K_el[ikk,ikk] 
                   for jkk in range(0,m_V*ndof_V):
                       f_el[jkk]-=K_el[jkk,ikk]*bc_val_V[m1]
                       K_el[ikk,jkk]=0
                       K_el[jkk,ikk]=0
                   #end for 
                   K_el[ikk,ikk]=K_ref
                   f_el[ikk]=K_ref*bc_val_V[m1]
                   h_el[:]-=G_el[ikk,:]*bc_val_V[m1]
                   h_el[:]-=Z_el[:,ikk]*bc_val_V[m1]
                   G_el[ikk,:]=0
                   Z_el[:,ikk]=0
                #end if 
            #end for 
        #end for 

        # assemble matrix and right hand side rhs
        for k1 in range(0,m_V):
            for i1 in range(0,ndof_V):
                ikk=ndof_V*k1+i1
                m1=ndof_V*icon_V[k1,iel]+i1
                for k2 in range(0,m_V):
                    for i2 in range(0,ndof_V):
                        jkk=ndof_V*k2+i2
                        m2 =ndof_V*icon_V[k2,iel]+i2
                        A_fem[m1,m2]+=K_el[ikk,jkk]
                    #end for
                #end for
                for k2 in range(0,m_P):
                    jkk=k2
                    m2=icon_P[k2,iel]
                    A_fem[m1,Nfem_V+m2]+=G_el[ikk,jkk]
                    A_fem[Nfem_V+m2,m1]+=G_el[ikk,jkk]
                    A_fem[Nfem_V+m2,m1]+=Z_el[jkk,ikk]
                #end for 
                b_fem[m1]+=f_el[ikk]
            #end for 
        #end for 
        for k2 in range(0,m_P):
            m2=icon_P[k2,iel]
            b_fem[Nfem_V+m2]+=h_el[k2]
        #end for 

    #end for iel

    if pnormalise and order==1: ######################## SCALE??!?!?
       A_fem[Nfem,Nfem_V:Nfem]=1
       A_fem[Nfem_V:Nfem,Nfem]=1

    print("build FE matrix: %.3f s" % (clock.time()-start))

    ###############################################################################
    # @@ solve system
    ###############################################################################
    start=clock.time()

    sol=sps.linalg.spsolve(sps.csr_matrix(A_fem),b_fem)

    print("solve time: %.3f s" % (clock.time()-start))

    ###########################################################################
    # @@ put solution (u,v,p) into separate arrays
    ###########################################################################
    start=clock.time()

    u,v=np.reshape(sol[0:Nfem_V],(nn_V,2)).T
    p=sol[Nfem_V:Nfem]*(eta0/Ly)

    print("     -> u (m,M) %.5e %.5e cm/yr" %(np.min(u)/cm_per_year,np.max(u)/cm_per_year))
    print("     -> v (m,M) %.5e %.5e cm/yr" %(np.min(v)/cm_per_year,np.max(v)/cm_per_year))
    print("     -> p (m,M) %.5e %.5e MPa" %(np.min(p)/MPa,np.max(p)/MPa))

    u_stats[istep,0]=np.min(u)/cm_per_year ; u_stats[istep,1]=np.max(u)/cm_per_year
    v_stats[istep,0]=np.min(v)/cm_per_year ; v_stats[istep,1]=np.max(v)/cm_per_year

    if pnormalise and order==1: print("     -> Lagrange multiplier: %.4e" % sol[Nfem])

    if debug: np.savetxt('velocity.ascii',np.array([x_V,y_V,u,v]).T,header='# x,y,u,v')

    print("split solution vector in u,v,p: %.3f s" % (clock.time()-start))

    ###########################################################################
    # @@ compute time step value with CFL condition 
    ###########################################################################
    start=clock.time()

    dt1=CFL_nb*min(hx,hy)/np.max(np.sqrt(u**2+v**2))
    dt2=CFL_nb*min(hx,hy)**2/kappa
    dt=min(dt1,dt2)

    if istep==0:
       model_time[istep]=dt
    else:
       model_time[istep]=model_time[istep-1]+dt

    dt_stats[istep]=dt 

    print('     -> dt1= %.6e yr ; dt2= %.6e yr ; dt= %.6e yr' % (dt1/year,dt2/year,dt/year))

    print("compute timestep: %.3f s" % (clock.time()-start))

    ###########################################################################
    # @@ normalise pressure
    ###########################################################################
    start=clock.time()

    if order==2:
       if pnormalise_type=='surface':
          int_p=0
          for iel in range(nel-nelx,nel):
              int_p+=hx*(p[icon_P[3,iel]]+p[icon_P[2,iel]])/2
          avrg_p=int_p/Lx

       if pnormalise_type=='volume':
          int_p=0
          for iel in range(0,nel):
              for iq in range(0,nq_per_dim):
                  for jq in range(0,nq_per_dim):
                      rq=qcoords[iq]
                      sq=qcoords[jq]
                      weightq=qweights[iq]*qweights[jq]
                      N_P=basis_functions_P(rq,sq,order)
                      pq=np.dot(N_P,p[icon_P[:,iel]])
                      dNdr_V=basis_functions_V_dr(rq,sq,order)
                      dNds_V=basis_functions_V_ds(rq,sq,order)
                      #jcb[0,0]=np.dot(dNdr_V,x_V[icon_V[:,iel]])
                      #jcb[0,1]=np.dot(dNdr_V,y_V[icon_V[:,iel]])
                      #jcb[1,0]=np.dot(dNds_V,x_V[icon_V[:,iel]])
                      #jcb[1,1]=np.dot(dNds_V,y_V[icon_V[:,iel]])
                      #JxWq=np.linalg.det(jcb)*weightq
                      JxWq=jcob*weightq
                      int_p+=pq*JxWq
                  #end for jq
              #end for iq
          #end for iel
          avrg_p=int_p/(Lx*Ly)

    print("     -> int_p %e " %(int_p))
    print("     -> avrg_p %e " %(avrg_p))

    p[:]-=avrg_p

    print("     -> p (m,M) %.4e %.4e " %(np.min(p),np.max(p)))

    if debug: np.savetxt('p_normalised.ascii',np.array([x_P,y_P,p]).T,header='# x,y,p')

    print("normalise pressure: %.3f s" % (clock.time()-start))

    ###########################################################################
    # @@ compute nodal pressure q (presure on V mesh)
    ###########################################################################
    start=clock.time()

    q=np.zeros(nn_V,dtype=np.float64)  
    count=np.zeros(nn_V,dtype=np.float64)  

    if order==1:
       for iel in range(0,nel):
           for k in range(0,m_V):
               q[icon_V[k,iel]]+=p[iel]
               count[icon_V[k,iel]]+=1
       q/=count

    if order==2:
       for iel in range(0,nel):
           q[icon_V[0,iel]]=p[icon_P[0,iel]]
           q[icon_V[1,iel]]=p[icon_P[1,iel]]
           q[icon_V[2,iel]]=p[icon_P[2,iel]]
           q[icon_V[3,iel]]=p[icon_P[3,iel]]
           q[icon_V[4,iel]]=(p[icon_P[0,iel]]+p[icon_P[1,iel]])*0.5
           q[icon_V[5,iel]]=(p[icon_P[1,iel]]+p[icon_P[2,iel]])*0.5
           q[icon_V[6,iel]]=(p[icon_P[2,iel]]+p[icon_P[3,iel]])*0.5
           q[icon_V[7,iel]]=(p[icon_P[3,iel]]+p[icon_P[0,iel]])*0.5
           q[icon_V[8,iel]]=(p[icon_P[0,iel]]+p[icon_P[1,iel]]+\
                             p[icon_P[2,iel]]+p[icon_P[3,iel]])*0.25

    if debug: np.savetxt('q.ascii',np.array([x_V,y_V,q]).T,header='# x,y,q')

    dqdt=(q[:]-q_prev[:])/dt

    print("     -> q (m,M) %.4e %.4e MPa" %(np.min(q)/MPa,np.max(q)/MPa))

    print("compute nodal pressure q: %.3f s" % (clock.time()-start))

    ###########################################################################
    # @@ build FE matrix for Temperature 
    ###########################################################################
    start=clock.time()

    A_fem=np.zeros((Nfem_T,Nfem_T),dtype=np.float64) # FE matrix 
    b_fem=np.zeros(Nfem_T,dtype=np.float64)          # FE rhs 
    B_mat=np.zeros((2,m_V),dtype=np.float64)   
    N_mat=np.zeros((m_V,1),dtype=np.float64)  
    Tvect=np.zeros(m_V,dtype=np.float64)   

    for iel in range (0,nel):

        Ka=np.zeros((m_V,m_V),dtype=np.float64)   # elemental advection matrix 
        Kd=np.zeros((m_V,m_V),dtype=np.float64)   # elemental diffusion matrix 
        MM=np.zeros((m_V,m_V),dtype=np.float64)   # elemental mass matrix 
        velq=np.zeros((1,2),dtype=np.float64)
        f_el=np.zeros(m_V,dtype=np.float64)

        Tvect[:]=T[icon_V[:,iel]]

        for iq in range(0,nq_per_dim):
            for jq in range(0,nq_per_dim):
                rq=qcoords[iq]
                sq=qcoords[jq]
                weightq=qweights[iq]*qweights[jq]
                N_V=basis_functions_V(rq,sq,order)
                dNdr_V=basis_functions_V_dr(rq,sq,order)
                dNds_V=basis_functions_V_ds(rq,sq,order)
                #jcb[0,0]=np.dot(dNdr_V,x_V[icon_V[:,iel]])
                #jcb[0,1]=np.dot(dNdr_V,y_V[icon_V[:,iel]])
                #jcb[1,0]=np.dot(dNds_V,x_V[icon_V[:,iel]])
                #jcb[1,1]=np.dot(dNds_V,y_V[icon_V[:,iel]])
                #jcbi=np.linalg.inv(jcb)
                #JxWq=np.linalg.det(jcb)*weightq
                JxWq=jcob*weightq
                dNdx_V=jcbi[0,0]*dNdr_V+jcbi[0,1]*dNds_V
                dNdy_V=jcbi[1,0]*dNdr_V+jcbi[1,1]*dNds_V
                xq=np.dot(N_V,x_V[icon_V[:,iel]])
                yq=np.dot(N_V,y_V[icon_V[:,iel]])
                uq=np.dot(N_V,u[icon_V[:,iel]])
                vq=np.dot(N_V,v[icon_V[:,iel]])
                Tq=np.dot(N_V,T[icon_V[:,iel]])
                rhoq=np.dot(N_V,rho[icon_V[:,iel]])
                dqdxq=np.dot(dNdx_V,q[icon_V[:,iel]])
                dqdyq=np.dot(dNdy_V,q[icon_V[:,iel]])
                exxq=np.dot(dNdx_V,u[icon_V[:,iel]])
                eyyq=np.dot(dNdy_V,v[icon_V[:,iel]])
                exyq=np.dot(dNdx_V,v[icon_V[:,iel]])*0.5+\
                     np.dot(dNdy_V,u[icon_V[:,iel]])*0.5

                velq[0,0]=uq
                velq[0,1]=vq
                B_mat[0,:]=dNdx_V[:]
                B_mat[1,:]=dNdy_V[:]

                exxqd=exxq-(exxq+eyyq)/3.
                eyyqd=eyyq-(exxq+eyyq)/3.
                ezzqd=    -(exxq+eyyq)/3.
                exyqd=exyq
                Phiq=2*eta0*(exxqd**2+eyyqd**2+2*exyqd**2) 
                #Phiq=2*eta0*(exxqd**2+eyyqd**2+ezzqd**2+2*exyqd**2) 

                if formulation=='BA' or formulation=='EBA': 
                   rho_lhs=rho0

                if formulation=='ALA' or formulation=='TALA': 
                   rho_lhs=rho_bar(rho0,alpha0,g0,gamma0,hcapa0,yq,Ly)

                # compute mass matrix
                MM+=np.outer(N_V,N_V)*rho_lhs*hcapa0*JxWq

                # compute diffusion matrix
                Kd+=B_mat.T.dot(B_mat)*hcond0*JxWq

                # compute advection matrix
                Ka+=np.outer(N_V,velq.dot(B_mat))*rho_lhs*hcapa0*JxWq

                # compute shear heating rhs term
                if formulation=='EBA' or formulation=='ALA' or formulation=='TALA': 
                   f_el[:]+=N_V[:]*Phiq*JxWq

                # compute adiabatic heating rhs term 
                if formulation=='EBA' or formulation=='ALA' or formulation=='TALA': 
                   #f_el[:]+=N_V[:]*alpha0*Tq*(uq*dqdxq+vq*dqdyq)*JxWq #using full pressure 
                   f_el[:]-=N_V[:]*alpha0*Tq*vq*rho_lhs*g0 *JxWq 

            # end jq
        # end iq

        A_el=MM+(Ka+Kd)*dt
        b_el=MM.dot(Tvect) + f_el*dt

        # apply boundary conditions
        for k1 in range(0,m_V):
            m1=icon_V[k1,iel]
            if bc_fix_T[m1]:
               Aref=A_el[k1,k1]
               for k2 in range(0,m_V):
                   m2=icon_V[k2,iel]
                   b_el[k2]-=A_el[k2,k1]*bc_val_T[m1]
                   A_el[k1,k2]=0
                   A_el[k2,k1]=0
               A_el[k1,k1]=Aref
               b_el[k1]=Aref*bc_val_T[m1]

        # assemble matrix and rhs
        for k1 in range(0,m_V):
            m1=icon_V[k1,iel]
            for k2 in range(0,m_V):
                m2=icon_V[k2,iel]
                A_fem[m1,m2]+=A_el[k1,k2]
            b_fem[m1]+=b_el[k1]

    # end iel

    print("build FEM matrix T: %.3f s" % (clock.time()-start))

    ###########################################################################
    # @@ solve system
    ###########################################################################
    start=clock.time()

    T=sps.linalg.spsolve(sps.csr_matrix(A_fem),b_fem)

    print("     -> T (m,M) %.4f %.4f C" %(np.min(T)-TKelvin,np.max(T)-TKelvin))

    T_stats[istep,0]=np.min(T)-TKelvin ; T_stats[istep,1]=np.max(T)-TKelvin

    print("solve T: %.3f s" % (clock.time()-start))

    ###########################################################################
    # @@ update density 
    ###########################################################################
    start=clock.time()

    for i in range(0,nn_V):
        rho[i]=density(T[i],q[i],y_V[i])

    drhodt=(rho[:]-rho_prev[:])/dt

    print("     -> rho (m,M) %.4f %.4f kg/m3" %(np.min(rho),np.max(rho)))

    print("compute density: %.3f s" % (clock.time()-start))

    ###########################################################################
    # @@ compute elemental strainrate, temperature gradient, density gradient 
    # all these quantities are only for plotting so elemental is ok (except
    # for heat flux on sides) 
    ###########################################################################
    start=clock.time()

    #e=np.zeros(nel,dtype=np.float64)  
    x_e=np.zeros(nel,dtype=np.float64)  
    y_e=np.zeros(nel,dtype=np.float64)  
    exx_e=np.zeros(nel,dtype=np.float64)  
    eyy_e=np.zeros(nel,dtype=np.float64)  
    exy_e=np.zeros(nel,dtype=np.float64)  
    dTdx_e=np.zeros(nel,dtype=np.float64)  
    dTdy_e=np.zeros(nel,dtype=np.float64)  
    Phi_e=np.zeros(nel,dtype=np.float64)  
    drhodx_e=np.zeros(nel,dtype=np.float64)
    drhody_e=np.zeros(nel,dtype=np.float64)
    u_e=np.zeros(nel,dtype=np.float64)
    v_e=np.zeros(nel,dtype=np.float64)
    T_e=np.zeros(nel,dtype=np.float64)
    dqdx_e=np.zeros(nel,dtype=np.float64)
    dqdy_e=np.zeros(nel,dtype=np.float64)
    divv_e=np.zeros(nel,dtype=np.float64)
    compr_e=np.zeros(nel,dtype=np.float64)

    qtop=0.
    qbottom=0.
    qleft=0.
    qright=0.
    iel=0
    for iely in range(0,nely):
        for ielx in range(0,nelx):
            rq=0.0
            sq=0.0
            N_V=basis_functions_V(rq,sq,order)
            dNdr_V=basis_functions_V_dr(rq,sq,order)
            dNds_V=basis_functions_V_ds(rq,sq,order)
            #jcb[0,0]=np.dot(dNdr_V,x_V[icon_V[:,iel]])
            #jcb[0,1]=np.dot(dNdr_V,y_V[icon_V[:,iel]])
            #jcb[1,0]=np.dot(dNds_V,x_V[icon_V[:,iel]])
            #jcb[1,1]=np.dot(dNds_V,y_V[icon_V[:,iel]])
            #jcbi=np.linalg.inv(jcb)
            dNdx_V=jcbi[0,0]*dNdr_V+jcbi[0,1]*dNds_V
            dNdy_V=jcbi[1,0]*dNdr_V+jcbi[1,1]*dNds_V
            x_e[iel]=np.dot(N_V,x_V[icon_V[:,iel]])
            y_e[iel]=np.dot(N_V,y_V[icon_V[:,iel]])
            exx_e[iel]=np.dot(dNdx_V,u[icon_V[:,iel]])
            eyy_e[iel]=np.dot(dNdy_V,v[icon_V[:,iel]])
            exy_e[iel]=np.dot(dNdx_V,v[icon_V[:,iel]])*0.5\
                      +np.dot(dNdy_V,u[icon_V[:,iel]])*0.5
            #e[iel]=np.sqrt(0.5*(exx_e[iel]**2+eyy_e[iel]**2)+exy_e[iel]**2)
            divv_e[iel]=exx_e[iel]+eyy_e[iel]
            u_e[iel]=np.dot(N_V,u[icon_V[:,iel]])
            v_e[iel]=np.dot(N_V,v[icon_V[:,iel]])
            T_e[iel]=np.dot(N_V,T[icon_V[:,iel]])
            dTdx_e[iel]=np.dot(dNdx_V,T[icon_V[:,iel]])
            dTdy_e[iel]=np.dot(dNdy_V,T[icon_V[:,iel]])
            dqdx_e[iel]=np.dot(dNdx_V,q[icon_V[:,iel]])
            dqdy_e[iel]=np.dot(dNdy_V,q[icon_V[:,iel]])
            drhodx_e[iel]=np.dot(dNdx_V,rho[icon_V[:,iel]])
            drhody_e[iel]=np.dot(dNdy_V,rho[icon_V[:,iel]])
            exxd=exx_e[iel]-(exx_e[iel]+eyy_e[iel])/3.
            eyyd=eyy_e[iel]-(exx_e[iel]+eyy_e[iel])/3.
            exyd=exy_e[iel]
            Phi_e[iel]=2.*eta0*(exxd**2+eyyd**2+2*exyd**2)    
            if iely==0:      qbottom+=-hcond0*dTdy_e[iel]*hx *-1
            if iely==nely-1: qtop   +=-hcond0*dTdy_e[iel]*hx * 1 
            if ielx==0:      qleft  +=-hcond0*dTdx_e[iel]*hy *-1
            if ielx==nelx-1: qright +=-hcond0*dTdx_e[iel]*hy * 1
            if iely==nely-1: Nu[istep]-=dTdy_e[iel]*hx *Ly/(Lx*Delta_Temp)

            if formulation=='ALA' or formulation=='TALA': 
               rhobarq=rho_bar(rho0,alpha0,g0,gamma0,hcapa0,y_e[iel],Ly)
               drhobardxq=np.dot(dNdx_V,nodal_rho_bar[icon_V[:,iel]]) 
               drhobardyq=np.dot(dNdy_V,nodal_rho_bar[icon_V[:,iel]])
               compr_e[iel]=(u_e[iel]*drhobardxq+v_e[iel]*drhobardyq)/rhobarq

            iel+=1
        # end for ielx
    # end for iely

    heatflux_boundary[istep,0]=qtop+qbottom+qleft+qright
    heatflux_boundary[istep,1]=qtop
    heatflux_boundary[istep,2]=qbottom
    heatflux_boundary[istep,3]=qleft
    heatflux_boundary[istep,4]=qright

    print("     -> exx (m,M) %.5e %.5e s^-1" %(np.min(exx_e),np.max(exx_e)))
    print("     -> eyy (m,M) %.5e %.5e s^-1" %(np.min(eyy_e),np.max(eyy_e)))
    print("     -> exy (m,M) %.5e %.5e s^-1" %(np.min(exy_e),np.max(exy_e)))
    print("     -> dTdx (m,M) %.4e %.4e K/m" %(np.min(dTdx_e),np.max(dTdx_e)))
    print("     -> dTdy (m,M) %.4e %.4e K/m" %(np.min(dTdy_e),np.max(dTdy_e)))

    print("     -> time= %.6f ; Nu= %.6f" %(model_time[istep]/year,Nu[istep]))

    if debug: np.savetxt('strainrate.ascii',np.array([x_e,y_e,exx_e,eyy_e,exy_e]).T,header='# x,y,exx,eyy,exy')

    print("compute sr, Nu: %.3f s" % (clock.time()-start))

    ###########################################################################
    # CBF approch: full matrix approach
    # the difficulty here is to know which area to ascribe the corner nodes...
    ###########################################################################
    start=clock.time()

    Residual=np.zeros(Nfem_T,dtype=np.float64)    
    area_CBF=np.zeros(nn_V,dtype=np.float64)
    qn_newCBF=np.zeros(nn_V,dtype=np.float64)
    Tvect_prev=np.zeros(m_V,dtype=np.float64)   

    for iel in range(0,nel):

        Tvect[:]=T[icon_V[:,iel]]
        Tvect_prev[:]=T_prev[icon_V[:,iel]]

        Ka=np.zeros((m_V,m_V),dtype=np.float64)   # elemental advection matrix 
        Kd=np.zeros((m_V,m_V),dtype=np.float64)   # elemental diffusion matrix 
        MM=np.zeros((m_V,m_V),dtype=np.float64)   # elemental mass matrix 
        velq=np.zeros((1,2),dtype=np.float64)
        f_el=np.zeros(m_V,dtype=np.float64)

        for iq in range(0,nq_per_dim):
            for jq in range(0,nq_per_dim):
                rq=qcoords[iq]
                sq=qcoords[jq]
                weightq=qweights[iq]*qweights[jq]
                N_V=basis_functions_V(rq,sq,order)
                dNdr_V=basis_functions_V_dr(rq,sq,order)
                dNds_V=basis_functions_V_ds(rq,sq,order)
                jcb[0,0]=np.dot(dNdr_V,x_V[icon_V[:,iel]])
                jcb[0,1]=np.dot(dNdr_V,y_V[icon_V[:,iel]])
                jcb[1,0]=np.dot(dNds_V,x_V[icon_V[:,iel]])
                jcb[1,1]=np.dot(dNds_V,y_V[icon_V[:,iel]])
                jcbi=np.linalg.inv(jcb)
                JxWq=np.linalg.det(jcb)*weightq
                #JxWq=jcob*weightq
                dNdx_V=jcbi[0,0]*dNdr_V+jcbi[0,1]*dNds_V
                dNdy_V=jcbi[1,0]*dNdr_V+jcbi[1,1]*dNds_V
                xq=np.dot(N_V,x_V[icon_V[:,iel]])
                yq=np.dot(N_V,y_V[icon_V[:,iel]])
                uq=np.dot(N_V,u[icon_V[:,iel]])
                vq=np.dot(N_V,v[icon_V[:,iel]])
                Tq=np.dot(N_V,T[icon_V[:,iel]])
                rhoq=np.dot(N_V,rho[icon_V[:,iel]])
                dqdxq=np.dot(dNdx_V,q[icon_V[:,iel]])
                dqdyq=np.dot(dNdy_V,q[icon_V[:,iel]])
                exxq=np.dot(dNdx_V,u[icon_V[:,iel]])
                eyyq=np.dot(dNdy_V,v[icon_V[:,iel]])
                exyq=np.dot(dNdx_V,v[icon_V[:,iel]])*0.5+\
                     np.dot(dNdy_V,u[icon_V[:,iel]])*0.5

                velq[0,0]=uq
                velq[0,1]=vq
                B_mat[0,:]=dNdx_V[:]
                B_mat[1,:]=dNdy_V[:]

                exxqd=exxq-(exxq+eyyq)/3.
                eyyqd=eyyq-(exxq+eyyq)/3.
                exyqd=exyq
                Phiq=2*eta0*(exxqd**2+eyyqd**2+2*exyqd**2)    

                #if use_BA or use_EBA:                                       #REVISIT!!
                rho_lhs=rho0
                #else:
                #   rho_lhs=rhoq

                # compute mass matrix
                MM+=np.outer(N_V,N_V)*rho_lhs*hcapa0*JxWq

                # compute diffusion matrix
                Kd+=B_mat.T.dot(B_mat)*hcond0*JxWq

                # compute advection matrix
                Ka+=np.outer(N_V,velq.dot(B_mat))*rho_lhs*hcapa0*JxWq


            # end jq
        # end iq

        R_el=MM.dot(Tvect-Tvect_prev)/dt+Ka.dot(Tvect)+Kd.dot(Tvect)

        # assemble residual vector 
        for k1 in range(0,m_V):
            Residual[icon_V[k1,iel]]+=R_el[k1]

    #end for iel

    print("     -> Residual (m,M) %.4e %.4e " %(np.min(Residual),np.max(Residual)))

    #print(Residual)

    # loop over elements that are on the boundary.
    # assign to each node half the length of the face
    # it belongs to. Corner nodes get two contributions.
    # In this case the sum of the area array is equal
    # to the perimeter of the domain.
    # this could be revisited. 

    iel=0
    for j in range(0,nely):
        for i in range(0,nelx):
            if j==0:
               hx=x_V[icon_V[1,iel]]-x_V[icon_V[0,iel]]
               area_CBF[icon_V[0,iel]]+=hx/6
               area_CBF[icon_V[1,iel]]+=hx/6
               area_CBF[icon_V[4,iel]]+=hx/3*2
            if j==nely-1:
               hx=x_V[icon_V[2,iel]]-x_V[icon_V[3,iel]]
               area_CBF[icon_V[2,iel]]+=hx/6 
               area_CBF[icon_V[3,iel]]+=hx/6 
               area_CBF[icon_V[6,iel]]+=hx/3*2
            iel+=1
        #end for
    #end for

    for k in range(0,nn_V):
        if area_CBF[k]>0: 
           qn_newCBF[k]=-Residual[k]/area_CBF[k]

    #qn_file=open('top_heat_flux_CBF_'+str(istep)+'.ascii',"w")
    #for k in range(nn_V-nnx,nn_V):
    #    qn_file.write("%.4e %.4e \n" %(x_V[k],qn_newCBF[k]))
    #qn_file.close()

    #qe_file=open('top_heat_flux_e_'+str(istep)+'.ascii',"w")
    #for iel in range(nel-nelx,nel):
    #    qe_file.write("%.4e %.4e \n" %(x_e[iel],-hcond0*dTdy_e[iel]))
    #qe_file.close()

    print("     -> qn (m,M) %.4e %.4e " %(np.min(qn_newCBF),np.max(qn_newCBF)))

    print("compute heat flux (CBF): %.3f s" % (clock.time()-start))

    ###########################################################################
    # @@ compute average of temperature, total mass 
    ###########################################################################
    start=clock.time()

    for iel in range(0,nel):
        for iq in range(0,nq_per_dim):
            for jq in range(0,nq_per_dim):
                rq=qcoords[iq]
                sq=qcoords[jq]
                weightq=qweights[iq]*qweights[jq]
                N_V=basis_functions_V(rq,sq,order)
                dNdr_V=basis_functions_V_dr(rq,sq,order)
                dNds_V=basis_functions_V_ds(rq,sq,order)
                #jcb[0,0]=np.dot(dNdr_V,x_V[icon_V[:,iel]])
                #jcb[0,1]=np.dot(dNdr_V,y_V[icon_V[:,iel]])
                #jcb[1,0]=np.dot(dNds_V,x_V[icon_V[:,iel]])
                #jcb[1,1]=np.dot(dNds_V,y_V[icon_V[:,iel]])
                #jcbi=np.linalg.inv(jcb)
                #JxWq=np.linalg.det(jcb)*weightq
                JxWq=jcob*weightq
                dNdx_V=jcbi[0,0]*dNdr_V+jcbi[0,1]*dNds_V
                dNdy_V=jcbi[1,0]*dNdr_V+jcbi[1,1]*dNds_V
                xq=np.dot(N_V,x_V[icon_V[:,iel]])
                yq=np.dot(N_V,y_V[icon_V[:,iel]])
                uq=np.dot(N_V,u[icon_V[:,iel]])
                vq=np.dot(N_V,v[icon_V[:,iel]])
                Tq=np.dot(N_V,T[icon_V[:,iel]])
                rhoq=np.dot(N_V,rho[icon_V[:,iel]])
                dqdxq=np.dot(dNdx_V,q[icon_V[:,iel]])
                dqdyq=np.dot(dNdy_V,q[icon_V[:,iel]])
                exxq=np.dot(dNdx_V,u[icon_V[:,iel]])
                eyyq=np.dot(dNdy_V,v[icon_V[:,iel]])
                exyq=np.dot(dNdx_V,v[icon_V[:,iel]])*0.5+\
                     np.dot(dNdy_V,u[icon_V[:,iel]])*0.5
                exxqd=exxq-(exxq+eyyq)/3.
                eyyqd=eyyq-(exxq+eyyq)/3.
                exyqd=exyq

                Tavrg[istep]+=Tq*JxWq
                mass[istep]+=rhoq*JxWq
                if formulation=='BA' or formulation=='EBA': 
                   ET[istep]+=rho0*hcapa0*Tq*JxWq
                else:
                   ET[istep]+=rhoq*hcapa0*Tq*JxWq  ## recompute rhoq?
                EG[istep]+=rhoq*g0*yq*JxWq               # !!!! g sign ?
                EK[istep]+=0.5*rhoq*(uq**2+vq**2)*JxWq
                adiab_heating[istep]+=alpha0*Tq*(uq*dqdxq+vq*dqdyq)*JxWq
                vrms[istep]+=(uq**2+vq**2)*JxWq
                visc_diss[istep]+=2.*eta0*(exxqd**2+eyyqd**2+2*exyqd**2)*JxWq
                work_grav[istep]+=(rhoq-rho0)*g0*vq*JxWq  # see text for justification # !!!! g sign ?
            # end jq
        # end iq
    # end iel
    Tavrg[istep]/=Lx*Ly
    vrms[istep]=np.sqrt(vrms[istep]/(Lx*Ly))/cm_per_year

    print("     -> vrms= %.6e ; Ra= %.6e ; vrmsdiff= %.6e " %\
         (vrms[istep],Ra,vrms[istep]-vrms[istep-1]))

    print("     -> avrg T= %.6e K" % Tavrg[istep])
    print("     -> mass  = %.6e kg/m" % mass[istep])

    print("compute <T>,M: %.3f s" % (clock.time()-start))

    ###########################################################################
    # compute average surface velocity
    # nodes at element top: 3--6--2 
    ###########################################################################

    avrg_vel=0
    for iel in range(nel-nelx,nel):
        uu=(u[icon_V[3,iel]]+u[icon_V[6,iel]])/2 #average velocity between 3&6
        avrg_vel+=abs(uu)*hx/2
        uu=(u[icon_V[6,iel]]+u[icon_V[2,iel]])/2 #average velocity between 6&2
        avrg_vel+=abs(uu)*hx/2
    avrg_vel/=Lx

    maxvelsurf=np.max(np.abs(u[nn_V-nnx:nn_V]))

    vsurf[istep]=avrg_vel/cm_per_year
    vsurfmax[istep]=maxvelsurf/cm_per_year

    print("     -> avrg top velocity= %.4e cm/yr" % (avrg_vel/cm_per_year))

    ###########################################################################
    # @@ plot of solution
    ###########################################################################
    start=clock.time()

    if visu==1 or istep%25==0:

       filename = foldername+'solution_{:04d}.vtu'.format(istep) 
       vtufile=open(filename,"w")
       vtufile.write("<VTKFile type='UnstructuredGrid' version='0.1' byte_order='BigEndian'> \n")
       vtufile.write("<UnstructuredGrid> \n")
       vtufile.write("<Piece NumberOfPoints=' %5d ' NumberOfCells=' %5d '> \n" %(nn_V,nel))
       #####
       vtufile.write("<Points> \n")
       vtufile.write("<DataArray type='Float32' NumberOfComponents='3' Format='ascii'> \n")
       for i in range(0,nn_V):
          vtufile.write("%10e %10e %10e \n" %(x_V[i],y_V[i],0.))
       vtufile.write("</DataArray>\n")
       vtufile.write("</Points> \n")
       #####
       vtufile.write("<CellData Scalars='scalars'>\n")
       #--
       if order==1:
          vtufile.write("<DataArray type='Float32' Name='p' Format='ascii'> \n")
          p.tofile(vtufile,sep=' ',format='%.4e')
          vtufile.write("</DataArray>\n")
       #--
       vtufile.write("<DataArray type='Float32' Name='dTdx' Format='ascii'> \n")
       dTdx_e.tofile(vtufile,sep=' ',format='%.4e')
       vtufile.write("</DataArray>\n")
       #--
       vtufile.write("<DataArray type='Float32' Name='dTdy' Format='ascii'> \n")
       dTdy_e.tofile(vtufile,sep=' ',format='%.4e')
       vtufile.write("</DataArray>\n")
       #--
       vtufile.write("<DataArray type='Float32' Name='drhodx' Format='ascii'> \n")
       drhodx_e.tofile(vtufile,sep=' ',format='%.4e')
       vtufile.write("</DataArray>\n")
       #--
       vtufile.write("<DataArray type='Float32' Name='drhody' Format='ascii'> \n")
       drhody_e.tofile(vtufile,sep=' ',format='%.4e')
       vtufile.write("</DataArray>\n")
       #--
       vtufile.write("<DataArray type='Float32' Name='alpha T v.gradp' Format='ascii'> \n")
       for iel in range (0,nel):
           vtufile.write("%e\n" % (alpha0*T_e[iel]*(u_e[iel]*dqdx_e[iel]+v_e[iel]*dqdy_e[iel])))
       vtufile.write("</DataArray>\n")
       #--
       vtufile.write("<DataArray type='Float32' Name='exx' Format='ascii'> \n")
       exx_e.tofile(vtufile,sep=' ',format='%.4e')
       vtufile.write("</DataArray>\n")
       #--
       vtufile.write("<DataArray type='Float32' Name='eyy' Format='ascii'> \n")
       eyy_e.tofile(vtufile,sep=' ',format='%.4e')
       vtufile.write("</DataArray>\n")
       #--
       vtufile.write("<DataArray type='Float32' Name='exy' Format='ascii'> \n")
       exy_e.tofile(vtufile,sep=' ',format='%.4e')
       vtufile.write("</DataArray>\n")
       #--
       vtufile.write("<DataArray type='Float32' Name='div(v)' Format='ascii'> \n")
       divv_e.tofile(vtufile,sep=' ',format='%.4e')
       vtufile.write("</DataArray>\n")
       #--
       vtufile.write("<DataArray type='Float32' Name='compr' Format='ascii'> \n")
       compr_e.tofile(vtufile,sep=' ',format='%.4e')
       vtufile.write("</DataArray>\n")
       #--
       vtufile.write("<DataArray type='Float32' Name='div(v)+compr' Format='ascii'> \n")
       vvv=divv_e+compr_e
       vvv.tofile(vtufile,sep=' ',format='%.4e')
       vtufile.write("</DataArray>\n")
       #--
       #vtufile.write("<DataArray type='Float32' Name='e (2nd inv.)' Format='ascii'> \n")
       #e.tofile(vtufile,sep=' ',format='%.4e')
       #vtufile.write("</DataArray>\n")
       #--
       vtufile.write("<DataArray type='Float32' Name='Phi' Format='ascii'> \n")
       Phi_e.tofile(vtufile,sep=' ',format='%.4e')
       vtufile.write("</DataArray>\n")
       #--
       vtufile.write("</CellData>\n")
       #####
       vtufile.write("<PointData Scalars='scalars'>\n")
       #--
       vtufile.write("<DataArray type='Float32' NumberOfComponents='3' Name='velocity (cm/year)' Format='ascii'> \n")
       for i in range(0,nn_V):
           vtufile.write("%10e %10e %10e \n" %(u[i]/cm_per_year,v[i]/cm_per_year,0.))
       vtufile.write("</DataArray>\n")
       #--
       vtufile.write("<DataArray type='Float32' NumberOfComponents='1' Name='rho' Format='ascii'> \n")
       rho.tofile(vtufile,sep=' ',format='%.4e')
       vtufile.write("</DataArray>\n")
       #--
       vtufile.write("<DataArray type='Float32' NumberOfComponents='1' Name='drho/dt' Format='ascii'> \n")
       drhodt.tofile(vtufile,sep=' ',format='%.4e')
       vtufile.write("</DataArray>\n")
       #--
       vtufile.write("<DataArray type='Float32' NumberOfComponents='1' Name='q' Format='ascii'> \n")
       q.tofile(vtufile,sep=' ',format='%.4e')
       vtufile.write("</DataArray>\n")
       #--
       vtufile.write("<DataArray type='Float32' NumberOfComponents='1' Name='q-q_bar' Format='ascii'> \n")
       qq=q-nodal_p_bar
       qq.tofile(vtufile,sep=' ',format='%.4e')
       vtufile.write("</DataArray>\n")
       #--
       vtufile.write("<DataArray type='Float32' NumberOfComponents='1' Name='CBF area' Format='ascii'> \n")
       area_CBF.tofile(vtufile,sep=' ',format='%.4e')
       vtufile.write("</DataArray>\n")
       #--
       vtufile.write("<DataArray type='Float32' NumberOfComponents='1' Name='CBF Residual' Format='ascii'> \n")
       Residual.tofile(vtufile,sep=' ',format='%.4e')
       vtufile.write("</DataArray>\n")
       #--
       vtufile.write("<DataArray type='Float32' NumberOfComponents='1' Name='alpha T dp/dt' Format='ascii'> \n")
       for i in range(0,nn_V):
           vtufile.write("%10e \n" % (alpha0*T[i]*dqdt[i]))
       vtufile.write("</DataArray>\n")
       #--
       vtufile.write("<DataArray type='Float32' Name='profile rho_bar' Format='ascii'> \n")
       nodal_rho_bar.tofile(vtufile,sep=' ',format='%.4e')
       vtufile.write("</DataArray>\n")
       #--
       vtufile.write("<DataArray type='Float32' Name='profile p_bar' Format='ascii'> \n")
       nodal_p_bar.tofile(vtufile,sep=' ',format='%.4e')
       vtufile.write("</DataArray>\n")
       #--
       vtufile.write("<DataArray type='Float32' Name='profile T_bar' Format='ascii'> \n")
       nodal_T_bar.tofile(vtufile,sep=' ',format='%.4e')
       vtufile.write("</DataArray>\n")
       #--
       vtufile.write("<DataArray type='Float32' NumberOfComponents='1' Name='T (C)' Format='ascii'> \n")
       TC=T-TKelvin
       TC.tofile(vtufile,sep=' ',format='%.4e')
       vtufile.write("</DataArray>\n")
       #--
       vtufile.write("<DataArray type='Float32' NumberOfComponents='1' Name='T-T_bar' Format='ascii'> \n")
       TC=T-nodal_T_bar
       TC.tofile(vtufile,sep=' ',format='%.4e')
       vtufile.write("</DataArray>\n")
       #--
       vtufile.write("</PointData>\n")
       #####
       vtufile.write("<Cells>\n")
       #--
       vtufile.write("<DataArray type='Int32' Name='connectivity' Format='ascii'> \n")
       if order==1:
          for iel in range (0,nel):
              vtufile.write("%d %d %d %d\n" %(icon_V[0,iel],icon_V[1,iel],icon_V[2,iel],icon_V[3,iel]))

       if order==2:
          for iel in range (0,nel):
              vtufile.write("%d %d %d %d %d %d %d %d %d\n" %(icon_V[0,iel],icon_V[1,iel],icon_V[2,iel],\
                                                             icon_V[3,iel],icon_V[4,iel],icon_V[5,iel],\
                                                             icon_V[6,iel],icon_V[7,iel],icon_V[8,iel]))
       vtufile.write("</DataArray>\n")
       #--
       vtufile.write("<DataArray type='Int32' Name='offsets' Format='ascii'> \n")
       for iel in range (0,nel):
           vtufile.write("%d \n" %((iel+1)*m_V))
       vtufile.write("</DataArray>\n")
       #--
       vtufile.write("<DataArray type='Int32' Name='types' Format='ascii'>\n")
       if order==1:
          for iel in range (0,nel):
              vtufile.write("%d \n" %9)
       if order==2:
          for iel in range (0,nel):
              vtufile.write("%d \n" %28)
       vtufile.write("</DataArray>\n")
       #--
       vtufile.write("</Cells>\n")
       #####
       vtufile.write("</Piece>\n")
       vtufile.write("</UnstructuredGrid>\n")
       vtufile.write("</VTKFile>\n")
       vtufile.close()

    print("generate vtu: %.3f s" % (clock.time()-start))

    ###########################################################################
    # export average profile
    ###########################################################################
    start=clock.time()

    if istep%25==0:

       Tprof=np.zeros(nny,dtype=np.float64)    
       Tbarprof=np.zeros(nny,dtype=np.float64)    
       yprof=np.zeros(nny,dtype=np.float64)    
       Tminprof=np.zeros(nny,dtype=np.float64)    
       Tmaxprof=np.zeros(nny,dtype=np.float64)    
       for j in range(0,nny):
           Tprof[j]=np.sum(T[0+j*nnx : nnx+j*nnx])/nnx
           Tminprof[j]=np.min(T[0+j*nnx : nnx+j*nnx])
           Tmaxprof[j]=np.max(T[0+j*nnx : nnx+j*nnx])
           yprof[j]=y_V[j*nnx]
           Tbarprof[j]=nodal_T_bar[j*nnx]

       filename=foldername+'Tprofile_{:04d}.ascii'.format(istep) 
       np.savetxt(filename,np.array([yprof,Tprof,Tminprof,Tmaxprof,Tbarprof]).T,\
                  header='y,<T>,Tmin,Tmax,Tbar',fmt='%.4e')

    print("generate T profile: %.3f s" % (clock.time()-start))

    ###########################################################################
    # @@ write to file 
    ###########################################################################
    start=clock.time()

    np.savetxt(foldername+'vrms_Nu.ascii',np.array([model_time[0:istep]/year,vrms[0:istep],Nu[0:istep]]).T,header='# t/year,vrms,Nu')
    np.savetxt(foldername+'vrms_Nu_adim.ascii',np.array([model_time[0:istep]/reftime,vrms[0:istep]/refvel,Nu[0:istep]]).T,header='# t/reftime,vrms/refvel,Nu')
    np.savetxt(foldername+'Tavrg.ascii',np.array([model_time[0:istep]/year,Tavrg[0:istep]]).T,header='# t/year,Tavrg')
    np.savetxt(foldername+'Tavrg_adim.ascii',np.array([model_time[0:istep]/reftime,Tavrg[0:istep]/refTemp]).T,header='# t/reftime,Tavrg/refTemp')
    np.savetxt(foldername+'M.ascii',np.array([model_time[0:istep]/year,mass[0:istep],mass[0:istep]/mass[0]]).T,header='# t/year,M,M/M0')
    np.savetxt(foldername+'EK.ascii',np.array([model_time[0:istep]/year,EK[0:istep]]).T,header='# t/year,EK')
    np.savetxt(foldername+'EG.ascii',np.array([model_time[0:istep]/year,EG[0:istep],EG[0:istep]-EG[0]]).T,header='# t/year,EG,EG-EG(0)')
    np.savetxt(foldername+'ET.ascii',np.array([model_time[0:istep]/year,ET[0:istep]]).T,header='# t/year,ET')
    np.savetxt(foldername+'viscous_dissipation.ascii',np.array([model_time[0:istep]/year,visc_diss[0:istep]]).T,header='# t/year,Phi')
    np.savetxt(foldername+'work_grav.ascii',np.array([model_time[0:istep]/year,work_grav[0:istep]]).T,header='# t/year,W')
    np.savetxt(foldername+'heat_flux_boundary.ascii',np.array([model_time[0:istep]/year,
                                                    heatflux_boundary[0:istep,0],\
                                                    heatflux_boundary[0:istep,1],\
                                                    heatflux_boundary[0:istep,2],\
                                                    heatflux_boundary[0:istep,3],\
                                                    heatflux_boundary[0:istep,4]]).T,header='# t/year,qtot,qtop,qbot,qleft,qright')
    np.savetxt(foldername+'adiabatic_heating.ascii',np.array([model_time[0:istep]/year,adiab_heating[0:istep]]).T,header='# t/year,ad.heat.')
    np.savetxt(foldername+'viscous_dissipation_adim.ascii',np.array([model_time[0:istep]/reftime,visc_diss[0:istep]/(refPress*refvel*Ly**2)]).T,header='# t/reftime,Phi')
    np.savetxt(foldername+'work_grav_adim.ascii',np.array([model_time[0:istep]/reftime,work_grav[0:istep]/(refPress*refvel*Ly**2)]).T,header='# t/reftime,W')
    np.savetxt(foldername+'conservation.ascii',np.array([model_time[0:istep]/year,visc_diss[0:istep],adiab_heating[0:istep],heatflux_boundary[0:istep,0]]).T,header='# t/reftime,W')
    np.savetxt(foldername+'u_stats.ascii',np.array([model_time[0:istep]/year,u_stats[0:istep,0],u_stats[0:istep,1]]).T,header='# t/year,min(u),max(u)')
    np.savetxt(foldername+'v_stats.ascii',np.array([model_time[0:istep]/year,v_stats[0:istep,0],v_stats[0:istep,1]]).T,header='# t/year,min(v),max(v)')
    np.savetxt(foldername+'T_stats.ascii',np.array([model_time[0:istep]/year,T_stats[0:istep,0],T_stats[0:istep,1]]).T,header='# t/year,min(T),max(T)')
    np.savetxt(foldername+'dt_stats.ascii',np.array([model_time[0:istep]/year,dt_stats[0:istep]]).T,header='# t/year,dt')
    np.savetxt(foldername+'vsurf.ascii',np.array([model_time[0:istep]/year,vsurf[0:istep]]).T,header='# t/year,vsurf')
    np.savetxt(foldername+'vsurfmax.ascii',np.array([model_time[0:istep]/year,vsurfmax[0:istep]]).T,header='# t/year,vsurf')

    if istep>0:
       np.savetxt(foldername+'dETdt.ascii',np.array([model_time[1:istep]/year,  ((ET[1:istep]-ET[0:istep-1])/dt)   ]).T,header='# t/year,ET')

    print("output stats: %.3f s" % (clock.time() - start))

    #####################################################################

    xi_rho=np.max(np.abs(rho-rho_prev))/np.max(rho_prev)
    xi_q=np.max(np.abs(q-q_prev))/np.max(q_prev)
    xi_T=np.max(np.abs(T-T_prev))/np.max(T_prev)

    print('     -> xi_q,rho,T %.3e %.3e %.3e' %(xi_q,xi_rho,xi_T))

    conv_file.write("%d %e %e %e \n" %(istep,xi_q,xi_rho,xi_T)) ; conv_file.flush()

    if xi_rho<tol_ss and xi_q<tol_ss and xi_T<tol_ss:
       print("*****converged*****")
       break 

    q_prev[:]=q[:]
    T_prev[:]=T[:]
    rho_prev[:]=rho[:]
    
conv_file.close()

################################################################################################
#@@ END OF TIMESTEPPING
################################################################################################

print("*******************************")
print("********** the end ************")
print("*******************************")
