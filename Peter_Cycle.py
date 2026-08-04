import os
import numpy as np
import matplotlib.pyplot as plt 

# ==========================================
# SETUP OUTPUT FOLDER
# ==========================================
output_folder = "spectra_plots"
os.makedirs(output_folder, exist_ok=True)

# ==========================================
# THEORETICAL FLUX MODEL PARAMETERS
# ==========================================

E0_GeV = 1500.0  # E_0 = 1.5 TeV ..... its a free parameter for normalization
E_max_p_GeV = 12.5e6 # 12.5 PeV Proton Cutoff .... this is also a free parameter for the model

# The normalization(Phi) and spectral index(Gamma) for each element, tuned based on the IceCube+IceTop 2019 data
Phi = {'H': 75000, 'He': 35000, 'O': 8000, 'Fe': 15200}
Phi_clubbed = {'N': 1200, 'Mg': 500, 'Si': 6000}
Z = {'H': 1, 'He': 2, 'O': 8, 'Fe': 26}
Z_clubbed = {'N': 7, 'Mg': 12, 'Si': 14}
Gamma = {'H': 2.74, 'He': 2.77, 'O': 2.68, 'Fe': 2.6}
Gamma_clubbed = {'N': 2.73, 'Mg': 2.68, 'Si': 2.7}
Colors = {'H': 'blue', 'He': 'orange', 'O': 'magenta', 'Fe': 'red', 'All': 'black'}

#==========================================
#  THEORETICAL FLUX FUNCTION
#==========================================

# The main function to compute the theoretical flux for a given element
def theory_flux_GeV(z, phi_table, gamma, E_max_p_GeV, E_GeV):
    phi_GeV = phi_table * 1e-9 
    return phi_GeV * ((E_GeV / E0_GeV)**-gamma) * np.exp(-E_GeV / (z * E_max_p_GeV))

E_array_GeV = np.logspace(5, 9, 1000)
E_array_eV = E_array_GeV * 1e9

# ==========================================
# SAVE PARAMETERS TO TEXT FILE
# ==========================================

param_file_path = os.path.join(output_folder, "model_parameters.txt")
with open(param_file_path, "w") as f:
    f.write("=========================================\n")
    f.write("          GLOBAL PARAMETERS\n")
    f.write("=========================================\n")
    f.write(f"E_base (Anchor Energy)  : {E0_GeV} GeV\n")
    f.write(f"E_max_proton (Cutoff)   : {E_max_p_GeV} GeV\n\n")
    
    f.write("=========================================\n")
    f.write("        MAIN ELEMENT PARAMETERS\n")
    f.write("=========================================\n")
    f.write(f"{'Element':<10} | {'Z':<5} | {'Phi (Norm)':<12} | {'Gamma':<10}\n")
    f.write("-" * 47 + "\n")
    for el in Z.keys():
        f.write(f"{el:<10} | {Z[el]:<5} | {Phi[el]:<12} | {Gamma[el]:<10}\n")
        
    f.write("\n=========================================\n")
    f.write("       CLUBBED ELEMENT PARAMETERS\n")
    f.write("=========================================\n")
    f.write(f"{'Element':<10} | {'Z':<5} | {'Phi (Norm)':<12} | {'Gamma':<10}\n")
    f.write("-" * 47 + "\n")
    for el in Z_clubbed.keys():
        f.write(f"{el:<10} | {Z_clubbed[el]:<5} | {Phi_clubbed[el]:<12} | {Gamma_clubbed[el]:<10}\n")

# ==========================================
#ICECUBE+ICETOP 2019 DATA PARSING || Paper :https://arxiv.org/abs/1906.04317 
# ==========================================
RAW_DATA_STRING = """
H   3548130 [3162280,3981070]   2.791000e-14    -0.00000000000000448/+0.00000000000000471   -0.00000000000001253/+0.00000000000001289
H   4466840 [3981070,5011870]   1.359000e-14    -0.0000000000000017/+0.00000000000000173    -0.00000000000000637/+0.00000000000000629
H   5623410 [5011870,6309570]   7.838000e-15    -0.000000000000001055/+0.000000000000001092 -0.000000000000003843/+0.00000000000000379
H   7079460 [6309570,7943280]   3.456000e-15    -5.42e-16/+5.63e-16 -0.000000000000002031/+0.000000000000002045
H   8912510 [7943280,10000000]  1.393000e-15    -2.01e-16/+2.07e-16 -7.85e-16/+8.16e-16
H   11220200    [10000000,12589300] 6.684000e-16    -1.462e-16/+1.55e-16    -4.106e-16/+4.335e-16
H   14125400    [12589300,15848900] 2.656000e-16    -6.01e-17/+6.35e-17 -1.771e-16/+1.943e-16
H   17782800    [15848900,19952600] 1.040000e-16    -2.3e-17/+2.301e-17 -6.43e-17/+7.27e-17
H   22387200    [19952600,25118900] 5.291000e-17    -1.556e-17/+1.671e-17   -3.677e-17/+4.417e-17
H   28183800    [25118900,31622800] 3.172000e-17    -8.07e-18/+8.51e-18 -2.218e-17/+2.168e-17
H   35481300    [31622800,39810700] 1.294000e-17    -4.05e-18/+4.12e-18 -1.082e-17/+1.037e-17
H   44668400    [39810700,50118700] 8.205000e-18    -1.609e-18/+1.022e-18   -4.838e-18/+4.461e-18
H   56234100    [50118700,63095700] 2.536000e-18    -6.46e-19/+6.91e-19 -1.167e-18/+1.866e-18
H   70794600    [63095700,79432800] 1.194000e-18    -3.79e-19/+4.31e-19 -7.96e-19/+1.246e-18
H   89125100    [79432800,100000000]    8.318000e-19    -2.957e-19/+2.574e-19   -6.256e-19/+2.819e-19
H   125893000   [100000000,158489000]   2.422000e-19    -1.118e-19/+7.03e-20    -1.441e-19/+1.101e-19
H   199526000   [158489000,251189000]   5.257000e-20    -1.781e-20/+1.589e-20   -3.663e-20/+1.86e-20
H   316228000   [251189000,398107000]   1.340000e-20    -4.37e-21/+4.06e-21 -6.31e-21/+8.45e-21
H   501187000   [398107000,630957000]   3.562000e-21    -2.825e-21/+3.316e-21   -2.908e-21/+5.462e-21
H   794328000   [630957000,1000000000]  1.600000e-23    -1.6e-23/+2.319e-21 -0/+2.115e-21
He  3548130 [3162280,3981070]   2.232000e-14    -0.00000000000000981/+0.00000000000000974   -0.00000000000000761/+0.00000000000000514
He  4466840 [3981070,5011870]   1.520000e-14    -0.00000000000000401/+0.00000000000000412   -0.00000000000000373/+0.00000000000000367
He  5623410 [5011870,6309570]   4.798000e-15    -0.000000000000002109/+0.000000000000002168 -0.000000000000002146/+0.000000000000001984
He  7079460 [6309570,7943280]   2.801000e-15    -0.000000000000001166/+0.000000000000001161 -0.00000000000000136/+0.000000000000001174
He  8912510 [7943280,10000000]  1.682000e-15    -4.06e-16/+4.12e-16 -3.01e-16/+2.19e-16
He  11220200    [10000000,12589300] 6.067000e-16    -3.12e-16/+3.049e-16    -2.295e-16/+1.549e-16
He  14125400    [12589300,15848900] 4.146000e-16    -1.407e-16/+1.399e-16   -8.04e-17/+5.92e-17
He  17782800    [15848900,19952600] 2.241000e-16    -6.49e-17/+6.74e-17 -2.9e-17/+1.08e-17
He  22387200    [19952600,25118900] 7.893000e-17    -3.603e-17/+3.526e-17   -2.571e-17/+1.885e-17
He  28183800    [25118900,31622800] 2.194000e-17    -1.693e-17/+1.668e-17   -7.38e-18/+1.121e-17
He  35481300    [31622800,39810700] 1.482000e-17    -7.08e-18/+7.72e-18 -5.21e-18/+7.18e-18
He  44668400    [39810700,50118700] 1.182000e-19    -1.18e-19/+3.143e-18    -1.18e-19/+2.046e-18
He  56234100    [50118700,63095700] 2.316000e-18    -1.38e-18/+1.379e-18    -9.48e-19/+4.49e-19
He  70794600    [63095700,79432800] 1.402000e-18    -9.22e-19/+8.58e-19 -1.067e-18/+1.1e-19
He  89125100    [79432800,100000000]    3.182000e-19    -3.182e-19/+6.307e-19   -0/+8.377e-19
He  125893000   [100000000,158489000]   8.100000e-21    -8.1e-21/+2.774e-19 -8.1e-21/+2.159e-19
He  199526000   [158489000,251189000]   < 3.264000e-20  -   -
He  316228000   [251189000,398107000]   1.000000e-24    -1e-24/+7.633e-21   -1e-24/+7e-23
He  501187000   [398107000,630957000]   4.096000e-21    -4.096e-21/+4.094e-21   -4.096e-21/+2.171e-21
He  794328000   [630957000,1000000000]  2.785000e-21    -2.785e-21/+1.181e-21   -2.785e-21/+1.65e-22
O-group 3548130 [3162280,3981070]   1.975000e-14    -0.00000000000000972/+0.000000000000009421  -0.00000000000000857/+0.00000000000000479
O-group 4466840 [3981070,5011870]   6.714000e-15    -0.000000000000005305/+0.000000000000005097 -0.000000000000005909/+0.000000000000002597
O-group 5623410 [5011870,6309570]   5.803000e-15    -0.000000000000002068/+0.000000000000001978 -0.00000000000000204/+0.000000000000001016
O-group 7079460 [6309570,7943280]   2.766000e-15    -0.000000000000001115/+0.000000000000001108 -0.000000000000001137/+6.9e-16
O-group 8912510 [7943280,10000000]  1.206000e-15    -3.95e-16/+3.86e-16 -3.55e-16/+1.12e-16
O-group 11220200    [10000000,12589300] 8.757000e-16    -3.037e-16/+3.055e-16   -2.852e-16/+1.583e-16
O-group 14125400    [12589300,15848900] 2.831000e-16    -1.354e-16/+1.352e-16   -1.531e-16/+5.94e-17
O-group 17782800    [15848900,19952600] 9.002000e-17    -7.871e-17/+7.627e-17   -9.002e-17/+6.196e-17
O-group 22387200    [19952600,25118900] 9.934000e-17    -3.663e-17/+3.712e-17   -6.989e-17/+3.545e-17
O-group 28183800    [25118900,31622800] 6.723000e-17    -1.528e-17/+1.538e-17   -3.49e-17/+1.441e-17
O-group 35481300    [31622800,39810700] 2.647000e-17    -6.25e-18/+6.14e-18 -2.095e-17/+1.069e-17
O-group 44668400    [39810700,50118700] 2.200000e-17    -3.11e-18/+2.03e-18 -1.149e-17/+3.4e-18
O-group 56234100    [50118700,63095700] 9.188000e-18    -1.493e-18/+1.517e-18   -4.586e-18/+3.184e-18
O-group 70794600    [63095700,79432800] 3.866000e-18    -8.49e-19/+8.89e-19 -2.925e-18/+2.045e-18
O-group 89125100    [79432800,100000000]    1.792000e-18    -6.01e-19/+5.22e-19 -1.792e-18/+7.19e-19
O-group 125893000   [100000000,158489000]   7.187000e-19    -2.751e-19/+1.536e-19   -7.187e-19/+4.681e-19
O-group 199526000   [158489000,251189000]   2.101000e-19    -4.52e-20/+3.96e-20 -1.786e-19/+7.31e-20
O-group 316228000   [251189000,398107000]   1.055000e-20    -1.055e-20/+1.058e-20   -1.055e-20/+3.217e-20
O-group 501187000   [398107000,630957000]   1.000000e-24    -1e-24/+3.993e-21   -1e-24/+0
O-group 794328000   [630957000,1000000000]  1.000000e-24    -1e-24/+1.561e-21   -1e-24/+2.915e-21
Fe-group    3548130 [3162280,3981070]   2.008000e-14    -0.00000000000000436/+0.0000000000000046    -0.00000000000000897/+0.00000000000001733
Fe-group    4466840 [3981070,5011870]   1.071000e-14    -0.00000000000000257/+0.00000000000000274   -0.00000000000000475/+0.00000000000000945
Fe-group    5623410 [5011870,6309570]   4.795000e-15    -8.94e-16/+9.49e-16 -0.000000000000002073/+0.000000000000004133
Fe-group    7079460 [6309570,7943280]   2.561000e-15    -4.77e-16/+4.89e-16 -0.000000000000001107/+0.000000000000002061
Fe-group    8912510 [7943280,10000000]  1.354000e-15    -1.65e-16/+1.76e-16 -4.96e-16/+9.89e-16
Fe-group    11220200    [10000000,12589300] 5.468000e-16    -1.395e-16/+1.428e-16   -2.907e-16/+5.366e-16
Fe-group    14125400    [12589300,15848900] 3.450000e-16    -5.48e-17/+5.67e-17 -1.447e-16/+2.791e-16
Fe-group    17782800    [15848900,19952600] 2.292000e-16    -3.32e-17/+3.52e-17 -9.53e-17/+1.529e-16
Fe-group    22387200    [19952600,25118900] 9.378000e-17    -1.726e-17/+1.759e-17   -5.213e-17/+9.01e-17
Fe-group    28183800    [25118900,31622800] 4.482000e-17    -6.79e-18/+7.03e-18 -2.183e-17/+4.418e-17
Fe-group    35481300    [31622800,39810700] 3.177000e-17    -3.28e-18/+3.53e-18 -1.539e-17/+2.486e-17
Fe-group    44668400    [39810700,50118700] 1.367000e-17    -1.45e-18/+1.62e-18 -6.3e-18/+1.353e-17
Fe-group    56234100    [50118700,63095700] 7.904000e-18    -8.42e-19/+8.53e-19 -4.19e-18/+6.535e-18
Fe-group    70794600    [63095700,79432800] 4.862000e-18    -4.41e-19/+4.45e-19 -2.142e-18/+3.552e-18
Fe-group    89125100    [79432800,100000000]    2.590000e-18    -2.93e-19/+2.99e-19 -1.135e-18/+1.809e-18
Fe-group    125893000   [100000000,158489000]   1.093000e-18    -1.21e-19/+1.35e-19 -4.8e-19/+6.83e-19
Fe-group    199526000   [158489000,251189000]   1.993000e-19    -3.34e-20/+3.54e-20 -8.15e-20/+1.818e-19
Fe-group    316228000   [251189000,398107000]   7.570000e-20    -1.043e-20/+1.092e-20   -3.116e-20/+2.111e-20
Fe-group    501187000   [398107000,630957000]   1.471000e-20    -2.51e-21/+2.86e-21 -1.33e-21/+4.19e-21
Fe-group    794328000   [630957000,1000000000]  2.481000e-21    -1.036e-21/+1.266e-21   -1.043e-21/+1.693e-21
AllParticles    3548130 [3162280,3981070]   9.004900e-14    ±8.4237e-17 -0.0000000000000058687/+0.0000000000000066752
AllParticles    4466840 [3981070,5011870]   4.612000e-14    ±5.383e-17  -0.0000000000000031722/+0.0000000000000037672
AllParticles    5623410 [5011870,6309570]   2.323400e-14    ±3.4246e-17 -0.000000000000001681/+0.0000000000000020252
AllParticles    7079460 [6309570,7943280]   1.158400e-14    ±2.1716e-17 -8.7362e-16/+0.0000000000000010305
AllParticles    8912510 [7943280,10000000]  5.635100e-15    ±1.3548e-17 -4.4578e-16/+5.2388e-16
AllParticles    11220200    [10000000,12589300] 2.697700e-15    ±8.346e-18  -2.1966e-16/+2.5376e-16
AllParticles    14125400    [12589300,15848900] 1.308300e-15    ±5.1748e-18 -9.4404e-17/+1.1737e-16
AllParticles    17782800    [15848900,19952600] 6.472800e-16    ±3.2409e-18 -4.7338e-17/+5.9226e-17
AllParticles    22387200    [19952600,25118900] 3.249600e-16    ±2.0445e-18 -2.3457e-17/+2.6609e-17
AllParticles    28183800    [25118900,31622800] 1.657200e-16    ±1.3e-18    -1.1554e-17/+1.3341e-17
AllParticles    35481300    [31622800,39810700] 8.600300e-17    ±8.3382e-19 -5.9613e-18/+6.8521e-18
AllParticles    44668400    [39810700,50118700] 4.399000e-17    ±5.3096e-19 -3.7695e-18/+4.3033e-18
AllParticles    56234100    [50118700,63095700] 2.194400e-17    ±3.3389e-19 -1.3697e-18/+2.1877e-18
AllParticles    70794600    [63095700,79432800] 1.132400e-17    ±2.1356e-19 -9.8301e-19/+8.6129e-19
AllParticles    89125100    [79432800,100000000]    5.531800e-18    ±1.329e-19  -4.8324e-19/+5.7379e-19
AllParticles    125893000   [100000000,158489000]   2.061900e-18    ±4.8202e-20 -1.4835e-19/+2.0509e-19
AllParticles    199526000   [158489000,251189000]   4.619000e-19    ±1.8086e-20 -4.2901e-20/+5.4912e-20
AllParticles    316228000   [251189000,398107000]   9.965800e-20    -4.37e-21/+4.06e-21 -6.31e-21/+8.45e-21
AllParticles    501187000   [398107000,630957000]   2.237100e-20    ±2.5016e-21 -1.2386e-21/+2.0616e-21
AllParticles    794328000   [630957000,1000000000]  5.283100e-21    ±9.6379e-22 -7.2014e-22/+1.0212e-21
"""


# developing dictioaries in dictionaties to sort the data ion wise and the organize each ions properties in a dictionary 
Data_Exp = {'H': {}, 'He': {}, 'O': {}, 'Fe': {}, 'All': {}}
for k in Data_Exp:
    Data_Exp[k] = {'E': [], 'F': [], 'err_d': [], 'err_u': []}

name_map = {'H': 'H', 'He': 'He', 'O-group': 'O', 'Fe-group': 'Fe', 'AllParticles': 'All'}


# stipping the raw data string and splitting it into lines, then parsing each line to extract the relevant data for each species
for line in RAW_DATA_STRING.strip().split('\n'):
    if not line.strip() or line.startswith('['): continue
    line = line.replace('< ', '<')
    parts = line.split()
    
    species = parts[0]
    if species not in name_map:
        continue
        
    key = name_map[species]
    E_GeV = float(parts[1])
    
    flux_str = parts[3]
    flux_val = float(flux_str[1:]) if flux_str.startswith('<') else float(flux_str)
    
    stat_str = parts[4]
    syst_str = parts[5] if len(parts) > 5 else '-'

    stat_d, stat_u = 0.0, 0.0
    if stat_str != '-':
        if '±' in stat_str:
            val = float(stat_str.replace('±', ''))
            stat_d, stat_u = val, val
        elif '/+' in stat_str:
            sd, su = stat_str.split('/+')
            stat_d, stat_u = abs(float(sd)), float(su)

    syst_d, syst_u = 0.0, 0.0
    if syst_str != '-':
        if '±' in syst_str:
            val = float(syst_str.replace('±', ''))
            syst_d, syst_u = val, val
        elif '/+' in syst_str:
            sd, su = syst_str.split('/+')
            syst_d, syst_u = abs(float(sd)), float(su)

    total_err_d = np.sqrt(stat_d**2 + syst_d**2)
    total_err_u = np.sqrt(stat_u**2 + syst_u**2)
    
    Data_Exp[key]['E'].append(E_GeV)
    Data_Exp[key]['F'].append(flux_val)
    Data_Exp[key]['err_d'].append(total_err_d)
    Data_Exp[key]['err_u'].append(total_err_u)

for k in Data_Exp:
    for metric in Data_Exp[k]:
        Data_Exp[k][metric] = np.array(Data_Exp[k][metric])


# ==========================================
# GENERATE AND SAVE INDIVIDUAL PLOTS
# ==========================================
for element in ['H', 'He', 'O', 'Fe']:
    plt.figure(figsize=(8, 6))

    #Plot Theoretical Line
    flux_raw = theory_flux_GeV(Z[element], Phi[element], Gamma[element], E_max_p_GeV, E_array_GeV)
    flux_scaled = flux_raw * (E_array_GeV**2.7)

    # SUM O + N + Mg + Si for the O-group intermediate spectrum
    if element == 'O':
        for c_el in Z_clubbed.keys():
            c_raw = theory_flux_GeV(Z_clubbed[c_el], Phi_clubbed[c_el], Gamma_clubbed[c_el], E_max_p_GeV, E_array_GeV)
            flux_scaled += c_raw * (E_array_GeV**2.7)
        theory_label = 'Theory: O-group (O+N+Mg+Si)'
        data_label = 'Data: O-group'
        title_text = 'IceCube+IceTop 2019: O-group Spectrum'
        file_name = "O_group_Spectrum.png"
    else:
        theory_label = f'Theory: {element}'
        data_label = f'Data: {element}'
        title_text = f'IceCube+IceTop 2019: {element} Spectrum'
        file_name = f"{element}_Spectrum.png"

    plt.plot(E_array_eV, flux_scaled, color=Colors[element], label=theory_label, linewidth=2)

    # Plot Data with Error Bars
    E_GeV_data = Data_Exp[element]['E']
    E_eV_data = E_GeV_data * 1e9
    F = Data_Exp[element]['F']
    err_d = Data_Exp[element]['err_d']
    err_u = Data_Exp[element]['err_u']
    
    scaled_F = F * (E_GeV_data**2.7)
    scaled_err_d = err_d * (E_GeV_data**2.7)
    scaled_err_u = err_u * (E_GeV_data**2.7)
    
    plt.errorbar(E_eV_data, scaled_F, yerr=[scaled_err_d, scaled_err_u],
                 fmt='o', color=Colors[element], label=data_label,
                 markersize=6, capsize=3, zorder=5)

    #  Saving
    plt.xscale('log')
    plt.yscale('log')
    plt.ylim(1e2, 2e4)
    plt.xlim(3e15, 1e18)
    plt.xlabel('Energy [eV]')
    plt.ylabel('$E^{2.7}J_Z(E)$ [GeV$^{1.7}$ m$^{-2}$ s$^{-1}$ sr$^{-1}$]')
    #plt.title(title_text)
    plt.legend()
    #plt.grid(True, which="both", ls="--", alpha=0.3)
    
    save_path = os.path.join(output_folder, file_name)
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()


# ==========================================
# GENERATE AND SAVE COMBINED PLOT
# ==========================================
plt.figure(figsize=(12, 7))

# Plot Theory Lines
Total_Theory = np.zeros_like(E_array_GeV)

for element in Z.keys():
    flux_raw = theory_flux_GeV(Z[element], Phi[element], Gamma[element], E_max_p_GeV, E_array_GeV)
    flux_scaled = flux_raw * (E_array_GeV**2.7)
    Total_Theory += flux_scaled

    if element == 'O':
        # Add intermediate clubbed fluxes to the O-group curve
        O_group_flux = flux_scaled.copy()
        for c_el in Z_clubbed.keys():
            c_raw = theory_flux_GeV(Z_clubbed[c_el], Phi_clubbed[c_el], Gamma_clubbed[c_el], E_max_p_GeV, E_array_GeV)
            c_scaled = c_raw * (E_array_GeV**2.7)
            Total_Theory += c_scaled
            O_group_flux += c_scaled
        plt.plot(E_array_eV, O_group_flux, color=Colors['O'], label='Theory: O-group', linewidth=1.5)
    else:
        plt.plot(E_array_eV, flux_scaled, color=Colors[element], label=f'Theory: {element}', linewidth=1.5)

plt.plot(E_array_eV, Total_Theory, color='black', linewidth=3, label='Theory: All-Particle')


# Plot Extracted Elements (Data)
for element in ['H', 'He', 'O', 'Fe']:
    E_GeV_data = Data_Exp[element]['E']
    E_eV_data = E_GeV_data * 1e9
    F = Data_Exp[element]['F']
    err_d = Data_Exp[element]['err_d']
    err_u = Data_Exp[element]['err_u']
    
    scaled_F = F * (E_GeV_data**2.7)
    scaled_err_d = err_d * (E_GeV_data**2.7)
    scaled_err_u = err_u * (E_GeV_data**2.7)
    
    label_text = 'Data: O-group' if element == 'O' else f'Data: {element}'
    
    plt.errorbar(E_eV_data, scaled_F, yerr=[scaled_err_d, scaled_err_u],
                 fmt='o', color=Colors[element], label=label_text,
                 markersize=5, capsize=3, zorder=5)

#  Plot Extracted All-Particle 
E_GeV_data = Data_Exp['All']['E']
E_eV_data = E_GeV_data * 1e9
F = Data_Exp['All']['F']
err_d = Data_Exp['All']['err_d']
err_u = Data_Exp['All']['err_u']

scaled_F = F * (E_GeV_data**2.7)
scaled_err_d = err_d * (E_GeV_data**2.7)
scaled_err_u = err_u * (E_GeV_data**2.7)

plt.errorbar(E_eV_data, scaled_F, yerr=[scaled_err_d, scaled_err_u],
             fmt='D', color='black', label='Data: All-Particle',
             markersize=6, capsize=3, zorder=6)

#  saving 
plt.xscale('log')
plt.yscale('log')
plt.ylim(1e3, 0.5e5)
plt.xlim(3e15, 1e18)
plt.xlabel('Energy [eV]')
plt.ylabel('$E^{2.7}J(E)$ [GeV$^{1.7}$ m$^{-2}$ s$^{-1}$ sr$^{-1}$]')
#plt.title('IceCube+IceTop 2019')
plt.legend(ncol=2)
#plt.grid(True, which="both", ls="--", alpha=0.3)

combined_save_path = os.path.join(output_folder, "Combined_Spectrum.png")
plt.savefig(combined_save_path, dpi=300, bbox_inches='tight')
#plt.show()

# ==========================================
# CALCULATE AND PLOT <ln A> vs ENERGY
# ==========================================

# Define atomic mass numbers A for all 7 modeled elements
A_main = {'H': 1.0, 'He': 4.0, 'O': 16.0, 'Fe': 56.0}
A_clubbed = {'N': 14.0, 'Mg': 24.0, 'Si': 28.0}

lnA_numerator = np.zeros_like(E_array_GeV)
total_raw_flux = np.zeros_like(E_array_GeV)

#  Sum over main elements (H, He, O, Fe)
for el in Z.keys():
    raw_flux = theory_flux_GeV(Z[el], Phi[el], Gamma[el], E_max_p_GeV, E_array_GeV)
    lnA_numerator += raw_flux * np.log(A_main[el])
    total_raw_flux += raw_flux

#  Sum over clubbed intermediate elements (N, Mg, Si)
for el in Z_clubbed.keys():
    raw_flux = theory_flux_GeV(Z_clubbed[el], Phi_clubbed[el], Gamma_clubbed[el], E_max_p_GeV, E_array_GeV)
    lnA_numerator += raw_flux * np.log(A_clubbed[el])
    total_raw_flux += raw_flux

# Calculate <ln A>
mean_ln_A = lnA_numerator / total_raw_flux

#  Plotting  
plt.figure(figsize=(10, 6))
plt.plot(E_array_eV, mean_ln_A, color='black', linewidth=2.5, label=r'Peters Cycle Model: $\langle \ln A \rangle$')

# Reference lines for pure Hydrogen and pure Iron limits
plt.axhline(y=np.log(1), color='blue', linestyle=':', alpha=0.6, label='Pure Proton (H, A=1)')
plt.axhline(y=np.log(56), color='red', linestyle=':', alpha=0.6, label='Pure Iron (Fe, A=56)')

plt.xscale('log')
plt.xlim(1e14, 1e18)
plt.ylim(-0.2, 4.3)
plt.xlabel('Energy [eV]', fontsize=13)
plt.ylabel(r'$\langle \ln A \rangle$', fontsize=13)
#plt.title(r'Mean Logarithmic Mass $\langle \ln A \rangle$ vs. Energy', fontsize=15)
plt.legend(loc='upper left', fontsize=10)
#plt.grid(True, which="both", ls="--", alpha=0.3)

lnA_save_path = os.path.join(output_folder, "lnA_vs_E.png")
plt.savefig(lnA_save_path, dpi=300, bbox_inches='tight')


#plt.show()
