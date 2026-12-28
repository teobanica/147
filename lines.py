"""Gd I level and wavelength checks for Sections 2 and 3.

Run beside checks.py. The inputs are included here and require no network.
The parity and J conditions identify candidates. They give no decay rates.
"""
from collections import Counter
from checks import air

# NIST Atomic Spectra Database, version 5.12, Gd I levels up to 27135.695.
# https://physics.nist.gov/PhysRefData/ASD/levels_form.html
# Triples of E (cm^-1), J and term. A trailing * marks odd parity.
# A lone * or - means an unlabeled odd or even term, respectively.
LEVELS = """
    0.000 2 9D*      215.124 3 9D*      532.977 4 9D*
  999.121 5 9D*     1719.087 6 9D*     6378.146 2 11F*
 6550.395 3 11F*    6786.184 4 11F*    6976.508 5 7D*
 7103.420 5 11F*    7234.910 4 7D*     7426.710 3 7D*
 7480.348 6 11F*    7562.457 2 7D*     7653.927 1 7D*
 7947.294 7 11F*    8498.434 8 11F*   10222.233 1 9F*
10359.905 2 9F*    10576.410 3 9F*    10883.505 4 9F*
10947.210 6 7F     11296.465 5 9F*    11685.594 4 11P*
11830.393 6 9F*    12057.164 5 11P*   12345.966 6 11P*
12486.547 7 9F*    12519.997 5 7F     13433.851 3 9P
13506.051 4 7F     13926.311 4 9P     14036.026 2 11F
14253.948 3 7F     14298.311 3 11F    14669.148 4 11F
14777.975 2 7F     15121.220 1 7F     15173.639 3 9P*
15174.000 5 11F    15289.035 0 7F     15519.180 4 9P*
15665.424 5 9P     15720.715 5 9P*    15744.826 2 9F*
15758.277 3 9F*    15758.651 1 9F*    15833.797 4 9F*
15852.245 6 11F    15972.270 0 7F*    15989.463 5 9F*
16012.884 1 7F*    16061.273 3 11D    16078.047 2 7F*
16165.993 3 7F*    16195.999 4 11D    16228.822 6 9F*
16296.617 4 7F*    16534.515 5 7F*    16758.940 7 9F*
16775.024 7 11F    16824.589 4 -      16885.739 5 11D
16920.400 3 7P     16923.378 2 7P     17015.950 6 7F*
17227.969 1 9F     17318.942 6 11D    17332.222 2 9D*
17362.198 3 9D*    17380.827 2 9F     17439.747 4 9D*
17600.818 5 9D*    17617.767 3 9F     17749.978 2 9D
17795.267 3 9D     17906.737 6 9D*    17909.944 8 11F
17930.516 4 9D     17973.611 4 9F     18014.403 7 11D
18070.257 6 9D     18083.642 5 9D     18509.198 5 9F
18993.172 3 7D*    19014.075 2 7D*    19022.740 4 7D*
19062.222 1 7D*    19085.785 5 7D*    19164.774 4 11P
19285.485 1 7D     19330.624 2 7D     19361.800 0 9G*
19375.576 1 9G*    19399.839 3 7D     19403.104 2 9G*
19445.555 3 9G*    19480.008 6 9F     19507.332 4 7D
19507.993 4 9G*    19525.374 5 11P    19574.024 3 9P*
19592.485 5 9G*    19682.130 6 9G*    19700.606 5 7D
19718.720 4 9P*    19781.555 7 9G*    19850.132 8 9G*
19978.775 5 9P*    20160.144 6 11P    20299.870 3 5F*
20303.800 2 5F*    20306.942 1 5F*    20324.722 4 5F*
20434.115 7 9F     20565.620 2 7P*    20588.292 5 5F*
20759.674 3 7P*    21152.850 4 7P*    21347.427 0 7F
21381.514 1 7F     21389.502 6 7G*    21439.715 5 7G*
21450.164 2 7F     21514.952 7 7G*    21543.156 3 7F
21544.680 4 7G*    21647.935 3 7G*    21674.730 4 7F
21745.650 2 7G*    21815.645 1 7G*    21857.475 3 9P
21905.353 5 7F     22225.537 4 9P     22334.508 2 -
22429.156 2 11F*   22452.867 6 7F     22563.824 3 9D
22602.550 3 11F*   22718.314 5 9P     22820.895 4 9D
22835.400 4 11F*   23103.660 1 -      23128.224 5 11F*
23196.410 5 9D     23215.028 2 -      23229.298 6 9D
23389.782 3 -      23479.211 6 11F*   23644.156 4 -
23883.504 7 11F*   23999.912 5 -      24255.103 7 9G
24332.715 8 11F*   24430.425 6 -      24458.988 2 7P
24655.639 2 9D     24660.325 5 -      24714.841 3 -
24849.514 4 -      24854.297 6 9G     24860.040 3 7P
24988.884 4 7D     25043.649 5 -      25069.179 1 11G
25164.640 2 11G    25253.838 3 7D     25337.755 2 7D
25352.706 1 7D     25376.313 7 -      25380.885 5 9G
25403.265 3 11G    25571.672 4 11G    25621.293 4 -
25658.055 6 *      25661.340 6 -      25676.890 7 *
25732.850 5 7D     25815.330 6 9D     25820.720 4 9G
25920.888 4 7P     25940.122 5 11G    26101.585 3 7F
26145.852 7 9F     26247.609 3 9G     26335.661 5 9D
26337.071 6 11G    26397.585 2 -      26451.785 4 -
26568.265 6 7F     26588.338 2 9G     26615.044 5 7F
26616.320 1 7F     26651.912 5 *      26730.757 3 5F
26742.308 0 7F     26834.311 1 9G     26866.385 4 7F
26870.393 7 11G    26882.867 2 5F     26924.525 7 7G
26955.249 1 5F     27026.088 4 11P*   27040.865 4 9F
27041.751 3 9F     27081.048 6 7G     27089.815 0 9G
27118.725 2 9F     27129.239 1 9F     27135.695 3 9P
"""

# Additional air wavelengths in nm to two decimal places. The keys are
# lower term values in 0.001 cm^-1. These wavelengths are calculated.
VISIBLE = {
    6378146:481.62, 6550395:485.65, 6786184:491.28,
    7234910:502.35, 7426710:507.24, 7562457:510.76,
    10359905:595.93, 10576410:603.72, 10883505:615.13, 11685594:647.07,
    8498434:592.33, 12345966:767.23,
}
# H. N. Russell (1950), DOI 10.1364/JOSA.40.000550, classified lines,
# Table IX. The tabulated wavelengths are in air, in angstroms.
RUSSELL = {6378146:4816.182, 6550395:4856.48, 8498434:5923.28}
# Outred (1978), Gd I. Wavenumber, quoted uncertainty, air wavelength.
OUTRED = {19718720:(7416.942,0.07,1347.8959), 17906737:(7469.557,0.10,1338.4015)}


def levels():
    values = LEVELS.split()
    assert len(values)==3*210
    table = {}
    for value,j,term in zip(values[::3],values[1::3],values[2::3]):
        energy = int(value.replace(".",""))
        assert energy not in table
        table[energy] = (int(j),term)
    return table


def survey():
    data = levels()
    assert data[27135695]==(3,"9P") and data[25376313]==(7,"-")
    assert data[27026088]==(4,"11P*")
    seen = set()
    for upper,expected,near,short,old in (
            (27135695, {2:13,3:15,4:17},40,13,{0,215124,532977}),
            (25376313, {6:10,7:6,8:3},14,7,{1719087,7480348,7947294,11830393,12486547})):
        j = data[upper][0]
        counts = Counter()
        nshort = nnear = 0
        print("Upper level",upper/1000,"cm^-1")
        for lower,(J,term) in data.items():
            if lower>=upper or not term.endswith("*") or abs(J-j)>1:
                continue
            counts[J] += 1
            gap = upper-lower
            # Integer comparisons for vacuum wavelengths 10^10/gap in nm.
            nnear += 300*gap<=10**10<=1850*gap
            if 800*gap>10**10:
                nshort += 1
                if lower not in old:
                    wl = air(gap/1000)
                    assert round(wl,2)==VISIBLE[lower]
                    print(term,J,lower/1000,"air nm",round(wl,5))
                    seen.add(lower)
                    if lower in RUSSELL:
                        # Numerical match to 0.001 nm, not a quoted error bar.
                        diff = RUSSELL[lower]/10-wl
                        assert abs(diff)<0.001
                        print("  Russell minus calculated, nm",round(diff,7))
            if lower in OUTRED:
                obs,tol,wl = OUTRED[lower]
                diff = gap/1000-obs
                assert abs(diff)<=tol and abs(air(obs)-wl)<0.002
                print("  Levels minus Outred, cm^-1",round(diff,3))
                seen.add(lower)
        print("Counts by J",dict(counts),"total",sum(counts.values()))
        print("Below 800 nm",nshort,"from 300 to 1850 nm",nnear)
        assert counts==expected and (nnear,nshort)==(near,short)
    assert seen==set(VISIBLE)|set(OUTRED) and set(RUSSELL)<=seen


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions.")
    survey()
    print("All level and wavelength checks passed.")
