# Stillinger-Weber potential for MoS2 (Kurniawan et al. 2022), for LAMMPS pair_style sw/angle/table.
# Y. Kurniawan, C. L. Petrie, K. J. Williams Jr., M. K. Transtrum, E. B. Tadmor, R. S. Elliott,
# D. S. Karls and M. Wen, "Bayesian, frequentist, and information geometric approaches to
# parametric uncertainty quantification of classical empirical interatomic potentials",
# J. Chem. Phys. 156, 214103 (2022).
# Source: OpenKIM SW_MX2_KurniawanPetrieWilliams_2021_MoS__MO_677328661525_000
# (driver SW_MX2__MD_242389978788_001), parameter file KurniawanPetrieWilliamsTranstrum_MoS2.params.
#
# pair_style: sw/angle/table
# angle table: MoS2_kurniawan.angle.table
# Converted by frictionsim2d.potentials.kim_sw_mx2: two-body terms and three-body
# radial factors exact; the KIM r_jk cutoff becomes a one-sided angle cutoff at
# r0 = 2.4400 A: Mo-centred 104.59 deg, S-centred none
# (cosine taper +-3 deg). Needs LAMMPS >= 19 Nov 2024.
#
# i j k epsilon sigma a lambda gamma cos(theta0) A B p q tol table keyword style N
Mo Mo Mo 1 6.16940454 0.899049489142 0 0.24929553412 0 18.431006 0.00641786321 4.73717813 0 0 MoS2_kurniawan.angle.table ZERO spline 1801
Mo Mo S  0 0 0 0 0 0 0 0 0 0 0 MoS2_kurniawan.angle.table ZERO spline 1801
Mo S  Mo 0 0 0 0 0 0 0 0 0 0 0 MoS2_kurniawan.angle.table ZERO spline 1801
Mo S  S  1 1.92967991 2.08683314737 4.28784076 0.797025968934 0.142856957992 8.83861305 1.04793603 8.26621744 0 0 MoS2_kurniawan.angle.table Mo_CENTRE spline 1801
S  Mo Mo 1 1.92967991 2.08683314737 14.4285026 0.797025968934 0.142856957992 8.83861305 1.04793603 8.26621744 0 0 MoS2_kurniawan.angle.table S_CENTRE spline 1801
S  Mo S  0 0 0 0 0 0 0 0 0 0 0 MoS2_kurniawan.angle.table ZERO spline 1801
S  S  Mo 0 0 0 0 0 0 0 0 0 0 0 MoS2_kurniawan.angle.table ZERO spline 1801
S  S  S  1 0.419048144 10.7853001253 0 3.67023460674 0 0.374633963 561.42927 2.66196913 0 0 MoS2_kurniawan.angle.table ZERO spline 1801
