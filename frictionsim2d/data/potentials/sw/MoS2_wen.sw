# Stillinger-Weber potential for MoS2 (Wen et al. 2017), for LAMMPS pair_style sw/angle/table.
# M. Wen, S. N. Shirodkar, P. Plechac, E. Kaxiras, R. S. Elliott and E. B. Tadmor,
# "A force-matching Stillinger-Weber potential for MoS2: Parameterization and Fisher
# information theory based sensitivity analysis", J. Appl. Phys. 122, 244301 (2017).
# Source: OpenKIM SW_MX2_WenShirodkarPlechac_2017_MoS__MO_201919462778_001
# (driver SW_MX2__MD_242389978788_001), parameter file WenShirodkarPlechac_2017_MoS2.params.
#
# pair_style: sw/angle/table
# angle table: MoS2_wen.angle.table
# Converted by frictionsim2d.potentials.kim_sw_mx2: two-body terms and three-body
# radial factors exact; the KIM r_jk cutoff becomes a one-sided angle cutoff at
# r0 = 2.4402 A: Mo-centred 104.58 deg, S-centred none
# (cosine taper +-3 deg). Needs LAMMPS >= 19 Nov 2024.
#
# i j k epsilon sigma a lambda gamma cos(theta0) A B p q tol table keyword style N
Mo Mo Mo 1 2.85295 1.94416305929 0 0.475519095428 0 3.9781804791 0.4446021306 5 0 0 MoS2_wen.angle.table ZERO spline 1801
Mo Mo S  0 0 0 0 0 0 0 0 0 0 0 MoS2_wen.angle.table ZERO spline 1801
Mo S  Mo 0 0 0 0 0 0 0 0 0 0 0 MoS2_wen.angle.table ZERO spline 1801
Mo S  S  1 2.17517 1.85131277096 7.4767529158 0.623690195847 0.142856957992 11.3797414404 0.5266688197 5 0 0 MoS2_wen.angle.table Mo_CENTRE spline 1801
S  Mo Mo 1 2.17517 1.85131277096 8.159518122 0.623690195847 0.142856957992 11.3797414404 0.5266688197 5 0 0 MoS2_wen.angle.table S_CENTRE spline 1801
S  Mo S  0 0 0 0 0 0 0 0 0 0 0 MoS2_wen.angle.table ZERO spline 1801
S  S  Mo 0 0 0 0 0 0 0 0 0 0 0 MoS2_wen.angle.table ZERO spline 1801
S  S  S  1 2.84133 1.59064944938 0 0.477463794526 0 1.1907355764 0.9015152673 5 0 0 MoS2_wen.angle.table ZERO spline 1801
