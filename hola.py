import pandas as pd
import numpy as np
from scipy.stats import nbinom
#import matplotlib.pyplot as plt

param = {}
# Etapa 1. Parámetros

param["age"] = 10
param["t_0"] = .5
param["k"] = .33
param["max_l"] = 14.54
param["max_w"] = 46.6
#param["m"] = float(input("Mortalidad natural"))
#param["maxbio"] = int(input("Biomasa máxima: "))
#param["L_50"] = float(input("Long al 50% de retención:"))
#param["L_75"] = float(input("Long al 75% de retención:"))
#param["first_age"] = int(input("Edad primera captura:"))
#param["maturity"] = int(input("Edad de primera madurez: "))
param["sel_1"] = 1.19
param["sel_2"] = .16
param["area_1"] = .728
param["area_2"] = 1800
#param["max_rec"] = int(input("Reclutamiento máximo:"))
#param["price"] = int(input("Precio:"))
param["prob"] = .9
#param["exit_entry"] = float(input("Patámetro de dinámica de la flota:"))
param["alfa"] = .33
param["beta"] = 0
param["ini_boat"] = 1
param["days_boat"] = 150
effort_ini = param["ini_boat"] * param["days_boat"]
#param["discount"] = float(input("Tasa de descuento:"))
## datos de distribución espacial
param["epsilon"] = 15
param["mu"] = 5
## datos del área de distribución
##param["rows"] = int(input("Número filas en el grid espacial:"))
#param["columns"] = int(input("Número columnas en el grid espacial:"))
##param["L_cell"] = float(input("Número filas en el grid espacial:"))
#param["W_cell"] = float(input("Número columnas en el grid espacial:"))
## datos de costos de navegación
#param["L_trip"] = int(input("Duración promedio de un viaje: "))
#param["speed"] = int(input("velocidad de navegación del bote: "))
#param["steaming_cost"] = int(input("Costo de navegación: "))
#param["operating_cost"] = int(input("Costo operativo por día: "))
#param["phi"] = int(input("Parámetro de fricción de distancia: "))
## datos de reclutamiento
param["alfa_rec"] = 3000000000
param["beta_rec"] = 3500
param["ini_rec"] = 6900

# Etapa 2. Variables biológicas por edad
edades = np.arange(1, param["age"] + 1)
Lon = param["max_l"] * (1 - np.exp(-param["k"] * (edades - param["t_0"])))
Peso = param["max_w"] * (1 - np.exp(-param["k"] * (edades - param["t_0"])))**3
Mort = param["alfa"] + param["beta"] / edades
Sel = 1 / (1 + np.exp(param["sel_1"]-param["sel_2"] * Lon))
Catch = -(np.log10(1-((param["area_1"]*Sel*param["prob"])/param["area_2"])))
Exp_rate = (Catch / (Catch + Mort)) * (1 - np.exp(-(Catch + Mort)))

df_var = pd.DataFrame({
    "Edad": edades,
    "Longitud": Lon,
    "Peso": Peso,
    "Mortalidad": Mort,
    "Selectividad": Sel,
    "Capturabilidad": Catch,
    "Tasa de Explotación": Exp_rate
})

print(df_var.to_string())

#Reclutamiento
Rec = (param["alfa_rec"] * param["ini_rec"]) / (param["beta_rec"] + param["ini_rec"])
Rec_time = [1990384615, 1990384615, 1948280283, 1948235473, 1948130158, 1947731679, 1946596911,
            1940768941, 1928726086, 1900186387, 1828573795, 1664533061, 1382349493, 1057773278,
            821323062, 797905380, 874715557, 1044284810, 1112534116, 1106981059, 1090537672,
            1083282743, 1079445949, 1081307327, 1107128744, 1131061102]    #vector temporal de reclutamiento

# Etapa 3. Matriz espacial

np.set_printoptions(threshold=np.inf, linewidth=200, suppress=True, formatter={'float_kind':lambda x: f"{x:.2f}"})
p = np.random.rand(25, 25)

# Evaluar la PMF en x = epsilon
spatial_area = nbinom.pmf(
    k=param["epsilon"],
    n=param["mu"],
    p=p
)

# Matriz normalizada
spatial_prob = spatial_area / spatial_area.sum()

# Etapa 3. Matriz espacial

Age = np.zeros((25,10,25,25))       #edad
Biom = np.zeros((25,10,25,25))      #biomasa
F = np.zeros((25,10,25,25))         #mortalidad por pesca
Yield = np.zeros((25,10,25,25))     #captura
ER = np.zeros((25,10,25,25))        #tasa de explotación

def update_age(recruitment,
               peso,
               mort,
               catch,
               effort,
               spatial_prob):

    Age = recruitment * spatial_prob
    Biom = Age * peso
    Biom_prob = Biom / Biom.sum()
    Effort = effort * Biom_prob
    F = catch * Effort
    Yield = Biom * (F/(F+mort)) * (1-np.exp(-(F+mort)))
    ER = (F/(F+mort))*(1-np.exp(-(F+mort)))
    return Age,Biom,F,Yield,ER


for t in range(25):
    # Reclutamiento del año
    if t == 0:
        recruitment = Rec
    else:
        recruitment = Rec_time[t-1]

    # Peso de la edad 1
    peso = df_var.loc[0, "Peso"] / 1e6

    # Mortalidad natural de la edad 1
    mort = df_var.loc[0, "Mortalidad"]

    # Capturabilidad de la edad 1
    catch = df_var.loc[0, "Capturabilidad"]

    Age[t,0], Biom[t,0], F[t,0], Yield[t,0], ER[t,0] = update_age(
        recruitment,
        peso,
        mort,
        catch,
        effort_ini,
        spatial_prob
    )

for t in range(25):

    print("="*70)
    print(f"Edad 1   Tiempo {t}")
    print("="*70)

    print("\n1. Número de individuos")
    print(Age[t,0])

    print("\n2. Biomasa")
    print(Biom[t,0])

    print("\n3. Mortalidad por pesca")
    print(F[t,0])

    print("\n4. Captura")
    print(Yield[t,0])

    print("\n5. Tasa de explotación")
    print(ER[t,0])