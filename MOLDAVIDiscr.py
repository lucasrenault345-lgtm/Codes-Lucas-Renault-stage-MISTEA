import numpy as np
import matplotlib
matplotlib.use("TkAgg")  # backend non interactif (pas de fenêtre GUI)
import matplotlib.pyplot as plt
import warnings
import random as rd 
warnings.filterwarnings("error")  # Transforme les RuntimeWarnings en exceptions visibles

# Ce code a pour objectif de simuler le modèle MOLDAVI (B. Meda, 2011) de l'évolution temporelle 
# d'un système d'élevage de poulets de chair, nous calculons dans la boucle à la fin du programme : 
# le poids vif (LW), la chaleur dans l'enclos (H), la température intérieur (T_in), l'eau dans l'enclos (W)
'''Inputs'''

Age1 = 2                               # Age de départ des volailles à l'arrivée dans l'élevage
Age2 = 20                             # Age at slutering 
Nhours = (Age2-Age1)*24                # Duration of simulation
N = 1000
ni = 30
LW1 = 0.03
LW2 = 2
B = 0.25
ri = 0.1 
bell = 1                                # Waterer type; is bell if equal to 1 and is "niple" if equals to 0
r_indoor = 0.9                           # indoor time proportion
V_house = 30                              # Volume of the simulation
G = 1256                                  # Volumetric thermal conductivity
T_indoor_0 = 293.15                         # Indoor initial temperature
Ts = 295.15                                  # Ideal temperature
T_WaterCooling = 305.15                       # Temperature of water in cooling system
DTs = 0.5                                      #
Water_house_0 = 10                              #
W_F_ratio = 0.2                                  # Water/Feed ratio, it allows to give the value of WaterDrinking(t,T,MP,LightWeight)
MP = 0.4                                          # Proportion of mas in food
Qmax = 200                                         # Arbitrary values for max and min air flows 
Qmin = 100
N_Bedding = 1                                       # Initials amounts of elements in litter
P_Bedding = 0                                           
K_Bedding = 0
Cu_Bedding = 0
Zn_Bedding = 0
DM_Bedding = 1
Water_Bedding = 1

N_BodyRetention = 0.03
P_BodyRetention = 0.0047
K_BodyRetention = 0.002
Cu_BodyRetention = 0.000003
Zn_BodyRetention = 0.000021

q_indoor = 0.5
q_outdoor = 0.01


def Euler(f,N,h,y0):
    y = np.empty(N)
    y[0]= y0
    t = 0
    for i in range(N-1):
        k1 = h * f(t, y[i])
        y[i+1] = y[i] + k1 
        t = t + h
    return y

def RK4(f,N,h,y0):
    y = np.empty(N)
    y[0]= y0
    t = 0
    for i in range(N-1):
        k1 = h * f(t, y[i])
        k2 = h * f(t + 0.5 * h, y[i] + 0.5 * k1)
        k3 = h * f(t + 0.5 * h, y[i] + 0.5 * k2)
        k4 = h * f(t + h, y[i] + k3)
 
        y[i+1] = y[i] + (k1 + 2 * k2 + 2 * k3 + k4) / 6
        t = t + h
    return y


def safedvd(a, b, eps=1e-12):
    return a / (b + eps * np.sign(b))  # évite la division par zéro

def safelog(x, eps=1e-12):
    return np.log(np.maximum(x, eps))  # évite log(0)

def safeexp(x):
    return np.exp(np.clip(x, -700, 700))  # évite les overflows dans np.exp

def ME(t,T,MP,LightWeight):
    #y = 0
    #if t < 360:
        #y = 2.882*4184       # We multiply by kcal value in J
    #else:
        #y = 3.105*4184
    return 1

def CP(t,T,MP,LightWeight): 
    #y = 0
    #if t < 360:
        #y = 0.231
    #else:
        #y = 0.2074 
    return 1

def LimitingAA(t,T,MP,LightWeight):
    #y = 0
    #if t < 360:
        #y = 0.0098
    #else:
        #y = 0.0091
    return 1

def ETemperature(t,T,MP,LightWeight):
    return 1          #valeur arbitraire temporaire

def FCR(MP):
    return 1.79+0.024*(48.3-MP)     # MP for Mash proportion (Quentin, 2004) 

                   #valeur arbitraire temporaire
 
def r(t,T,MP,LightWeight): 
    #if T >= Ts + 10:
        #return ri*15
    #else :
    return ri
     
def Age(t):                     # broilers age in days (constant average mortality)
    return Age1 + t/ 24

def nb(t,T,MP,LightWeight):                                      # Number of broilers (constant mortality)
    return ni*(1-r(t,T,MP,LightWeight)*(Age(t)-Age1)/(Age2-Age1))


'''HEAT'''

def T_outdoor(t,T,MP,LightWeight):                            # Valeur arbitraire
    return 293.15 + 5*np.cos(t*np.pi/12)

def HeatTotBroiler(t,T,MP,LightWeight):
    return 3600*10.62*(LightWeight**(0.75))*max(1000+20*(293.15-T),750)/1000   # Def avec le max incomprise donc de coté
     
def HeatSensibleBroiler(t,T,MP,LightWeight):
    return  max(0.05*HeatTotBroiler(t,T,MP,LightWeight),0.61*HeatTotBroiler(t,T,MP,LightWeight)-(0.228*(T**2))/1000)*3600

def HeatLatentBroiler(t,T,MP,LightWeight):
    return HeatTotBroiler(t,T,MP,LightWeight) - HeatSensibleBroiler(t,T,MP,LightWeight)

def Q_house(t,T,MP,LightWeight):
    return Qmin+(Qmax - Qmin)*min(1,max(0,(T-Ts)/DTs))

def HeatVentilation(t,T,MP,LightWeight):
    return Q_house(t,T,MP,LightWeight)*(T - T_outdoor(t,T,MP,LightWeight))*1.2*1010

def Q_cooling(t,T,MP,LightWeight):
    if T > Ts + 5:                  # Modèle arbitraire 
        return 100
    else:
        return 0

def HeatCooling(t,T,MP,LightWeight):
    return 1000*Q_cooling(t,T,MP,LightWeight)/(2.45*10**(6))

def HeatTotLitter(t,T,MP,LightWeight):
    return 0.1*nb(t,T,MP,LightWeight)*HeatTotBroiler(t,T,MP,LightWeight)

def HeatSensibleLitter(t,T,MP,LightWeight):
    return 0.3*HeatTotLitter(t,T,MP,LightWeight)

def HeatLatentLitter(t,T,MP,LightWeight):
    return 0.7*HeatTotLitter(t,T,MP,LightWeight)

def HeatHeating(t,T,MP,LightWeight):
    if  Ts > T_outdoor(t,T,MP,LightWeight) :
        return (Ts-T_outdoor(t,T,MP,LightWeight))*(Qmin*1.2*1010+G*V_house*3600)
    else :
        return 0                         # Définir T_outdoor

def Propane(t,T,MP,LightWeight):
    return HeatHeating(t,T,MP,LightWeight)/(46.4*10**(6))

def HeatLossesWalls(t,T,MP,LightWeight):
    return G*V_house*(T-T_outdoor(t,T,MP,LightWeight))*3600

def WaterHeating(t,T,MP,LightWeight):
    return HeatHeating(t,T,MP,LightWeight)*(3.6*(13.8-12.9))/(2.45*(10**6))

def WaterCooling(t,T,MP,LightWeight):
    return 1000*Q_cooling(t,T,MP,LightWeight)

def WaterVentilation(t,T,MP,LightWeight):
    return Q_house(t,T,MP,LightWeight)*1.2*(q_outdoor-q_indoor)                   

                      
                      
"""Litter"""


def WaterEvapLitter(t,T,MP,LightWeight):
    return HeatLatentLitter(t,T,MP,LightWeight)/(2.45*10**(6))

def CO2_Litter(t,T,MP,LightWeight):
    return HeatLatentLitter(t,T,MP,LightWeight)*0.185*44/24

def DM_Respiration(t,T,MP,LightWeight):
    return CO2Broiler(t,T,MP,LightWeight)*2*12/44 

def WaterMetabolicLitter(t,T,MP,LightWeight):
    return 18*CO2_Litter(t,T,MP,LightWeight)/44

def WaterEvapBroiler(t,T,MP,LightWeight):
    return HeatLatentBroiler(t,T,MP,LightWeight)/(2.45*10**(6))

def WaterEvapBroiler_house(t,T,MP,LightWeight):
    return WaterEvapBroiler(t,T,MP,LightWeight)*r_indoor

def WaterEvapBroiler_outdoor(t,T,MP,LightWeight):
    return WaterEvapBroiler(t,T,MP,LightWeight)*(1-r_indoor)

def CO2Broiler(t,T,MP,LightWeight):
    return HeatTotBroiler(t,T,MP,LightWeight)*(0.185/(1000*3600))*(44/24)

'''Feed'''

Water_Feed = 0.2                # Valeur arbitraire de ratio d'eau contenu dans la nourriture

N_content = 0.01                    # Proportion in feed (kg/kg) 
P_content = 0.0042
K_content = 0.0075
Cu_content = 0
Zn_content = 0

def N_ingested(t,T,MP,LightWeight):
    return Feed(t,T,MP,LightWeight)*N_content

def P_ingested(t,T,MP,LightWeight):
    return Feed(t,T,MP,LightWeight)*P_content

def K_ingested(t,T,MP,LightWeight):
    return Feed(t,T,MP,LightWeight)*K_content

def Cu_ingested(t,T,MP,LightWeight):
    return Feed(t,T,MP,LightWeight)*Cu_content

def Zn_ingested(t,T,MP,LightWeight):
    return Feed(t,T,MP,LightWeight)*Zn_content

def N_Retained(LightWeight):
    return N_BodyRetention*LightWeight*10**(-3)

def P_Retained(LightWeight):
    return P_BodyRetention*LightWeight*10**(-3)

def K_Retained(LightWeight):
    return K_BodyRetention*LightWeight*10**(-3)

def Cu_Retained(LightWeight):
    return Cu_BodyRetention*LightWeight*10**(-6)

def Zn_Retained(LightWeight):
    return Zn_BodyRetention*LightWeight*10**(-6)


def Feed(t,T,MP,LightWeight):
    return FCR(MP)*LightWeight                 

def Water_Drinking(t,T,MP,LightWeight):
    return Feed(t,T,MP,LightWeight)*W_F_ratio


def N_Excrected(t,T,MP,LightWeight):
    return N_ingested(t,T,MP,LightWeight) - N_Retained(LightWeight)

def P_Excrected(t,T,MP,LightWeight):
    return P_ingested(t,T,MP,LightWeight) - P_Retained(LightWeight)

def K_Excrected(t,T,MP,LightWeight):
    return K_ingested(t,T,MP,LightWeight) - K_Retained(LightWeight)

def Cu_Excrected(t,T,MP,LightWeight):
    return Cu_ingested(t,T,MP,LightWeight) - Cu_Retained(LightWeight)

def Zn_Excrected(t,T,MP,LightWeight):
    return Zn_ingested(t,T,MP,LightWeight) - Zn_Retained(LightWeight)

def N_Excrected_house(t,T,MP,LightWeight):
    return N_Excrected(t,T,MP,LightWeight)*r_indoor

def P_Excrected_house(t,T,MP,LightWeight):
    return P_Excrected(t,T,MP,LightWeight)*r_indoor

def K_Excrected_house(t,T,MP,LightWeight):
    return K_Excrected(t,T,MP,LightWeight)*r_indoor

def Cu_Excrected_house(t,T,MP,LightWeight):
    return Cu_Excrected(t,T,MP,LightWeight)*r_indoor

def Zn_Excrected_house(t,T,MP,LightWeight):
    return Zn_Excrected(t,T,MP,LightWeight)*r_indoor

def N_Excrected_outdoor(t,T,MP,LightWeight):
    return N_Excrected(t,T,MP,LightWeight)*(1-r_indoor)

def P_Excrected_outdoor(t,T,MP,LightWeight):
    return P_Excrected(t,T,MP,LightWeight)*(1-r_indoor)

def K_Excrected_outdoor(t,T,MP,LightWeight):
    return K_Excrected(t,T,MP,LightWeight)*(1-r_indoor)

def Cu_Excrected_outdoor(t,T,MP,LightWeight):
    return Cu_Excrected(t,T,MP,LightWeight)*(1-r_indoor)

def Zn_Excrected_outdoor(t,T,MP,LightWeight):
    return Zn_Excrected(t,T,MP,LightWeight)*(1-r_indoor)

def WaterRetention(t,T,MP,LightWeight):
    return 0.7

def DM_Retention(t,T,MP,LightWeight):
    return 0.3

def DM_Retained(t,T,MP,LightWeight):
    return 0.001*DM_Retention(t,T,MP,LightWeight)*LightWeight

def WaterRetained(t,T,MP,LightWeight):
    return 0.001*WaterRetention(t,T,MP,LightWeight)*LightWeight

def Water_Excrected(t,T,MP,LightWeight):
    return Water_Drinking(t,T,MP,LightWeight)+Water_Feed*Feed(t,T,MP,LightWeight)
    WaterMetabolic(t,T,MP,LightWeight)-WaterEvapBroiler(t,T,MP,LightWeight)-WaterRetained(t,T,MP,LightWeight)

def Water_Excrected_house(t,T,MP,LightWeight):
    return r_indoor*Water_Excrected(t,T,MP,LightWeight)

def Water_Excrected_outdoor(t,T,MP,LightWeight):
    return (1 - r_indoor)*Water_Excrected(t,T,MP,LightWeight)

def DM_Respiration(t,T,MP,LightWeight):
    return CO2Broiler(t,T,MP,LightWeight)*2*12/44

def DM_Feed(t,T,MP,LightWeight):
    return Feed(t,T,MP,LightWeight)*(1 - Water_Feed)

def DM_Excrected(t,T,MP,LightWeight):
    return DM_Feed(t,T,MP,LightWeight) - DM_Retained(t,T,MP,LightWeight) - DM_Respiration(t,T,MP,LightWeight)

def DM_Excrected_house(t,T,MP,LightWeight):
    return r_indoor*DM_Excrected(t,T,MP,LightWeight)

def DM_Excrected_outdoor(t,T,MP,LightWeight):
    return DM_Excrected(t,T,MP,LightWeight) - DM_Excrected_house(t,T,MP,LightWeight)

def Moisture_Litter(t,T,MP,LightWeight):
    return safedvd(Water_Litter(t,T,MP,LightWeight),Mass_Litter(t,T,MP,LightWeight))

def VF_NH3_Litter_moisture(t,T,MP,LightWeight):
    if Moisture_Litter(t,T,MP,LightWeight) <= 0.05:
        return 0.09*Moisture_Litter(t,T,MP,LightWeight)
    elif 0.45 <= Moisture_Litter(t,T,MP,LightWeight) <= 0.55:
        return 1
    else:
        return -2.6*(10**(-4))*(Moisture_Litter(t,T,MP,LightWeight)**2)+(2.55*10**(-2))*Moisture_Litter(t,T,MP,LightWeight)+0.39

def VF_N2O_Litter_moisture(t,T,MP,LightWeight):
    if Moisture_Litter(t,T,MP,LightWeight) < 0.3:
        return 0.33*Moisture_Litter(t,T,MP,LightWeight)
    elif 0.3 < Moisture_Litter(t,T,MP,LightWeight) <= 0.6:
        return 0.03*Moisture_Litter(t,T,MP,LightWeight)-0.8
    elif 0.6 < Moisture_Litter(t,T,MP,LightWeight) <= 0.75:
        return 1
    elif 0.75 < Moisture_Litter(t,T,MP,LightWeight) <= 0.9:
        return 5.5-0.06*Moisture_Litter(t,T,MP,LightWeight)
    else:
        return 0.1

def VF_NH3_Litter_age(Litter_Age):
    if Litter_Age == 0:      # New Litter
        return 1
    elif 1 <= Litter_Age <= 3:
        return 0.21*Litter_Age+1.03
    else:
        return 2

def VF_NTot_Litter_age(Litter_Age):
    if Litter_Age == 0:      # New Litter
        return 1
    elif 1 <= Litter_Age <= 3:
        return 0.18*Litter_Age+0.97
    else:
        return 1.8

def VF_Ntot_Waterer_type(Wtype):
    if Wtype == 1:                     # Wtype == 1 means that farmer use bells.
        return 1.5
    else:
        return 1

def VF_NH3_Waterer_type(Wtype):
    if Wtype == 1:
        return 1.3
    else:
        return 1

def VF_Litter_treatement(t,T,MP,LightWeight):
    return 1                        # Par défault, sans traitement, cela vaut 1

'''Litter emission'''

EF_NH3_indoor = 0.25
EF_N2O_indoor = 0.01
EF_NTot_indoor = 0.4
EF_NH3_outdoor = 0.0125
EF_N2O_outdoor = 0.02
EF_Ntot_outdoor = 0.6

def NH3_Litter(t,T,MP,LightWeight,Litter_Age,Wtype):
    return nb(t,T,MP,LightWeight)*N_Excrected_house(t,T,MP,LightWeight)*EF_NH3_indoor*VF_NH3_Waterer_type(Wtype)*VF_NH3_Litter_moisture(t,T,MP,LightWeight)*VF_Litter_treatement(t,T,MP,LightWeight)*VF_NH3_Litter_age(Litter_Age)

def N2O_Litter(t,T,MP,LightWeight,Litter_Age,Wtype):
    return nb(t,T,MP,LightWeight)*N_Excrected_house(t,T,MP,LightWeight)*EF_N2O_indoor*VF_Litter_treatement(t,T,MP,LightWeight)

def N2_Litter(t,T,MP,LightWeight,Litter_Age,Wtype):
    return nb(t,T,MP,LightWeight)*N_Excrected_house(t,T,MP,LightWeight)*EF_NTot_indoor*VF_Ntot_Waterer_type(Wtype)*VF_Litter_treatement(t,T,MP,LightWeight) - NH3_Litter(t,T,MP,LightWeight,Litter_Age,Wtype) - N2O_Litter(t,T,MP,LightWeight,Litter_Age,Wtype)         

def OM_Excrected_house(t,T,MP,LightWeight):
    return 1.7*DM_Excrected_house(t,T,MP,LightWeight)/2

def CH4_Litter(t,T,MP,LightWeight):
    return nb(t,T,MP,LightWeight)*OM_Excrected_house(t,T,MP,LightWeight)*3.62*10**(-3)                 
                          

def P_Litter(t,T,MP,LightWeight):
    y = P_Beddding
    for i in range(1,Nhours+1):
        y += nb(i,T)*P_Excrected_house(i,T)
    return y
    
def K_Litter(t,T,MP,LightWeight):
    y = K_Beddding
    for i in range(1,Nhours+1):
        y += nb(i,T)*K_Excrected_house(i,T)
    return y
                          
def Cu_Litter(t,T,MP,LightWeight):
    y = Cu_Beddding
    for i in range(1,Nhours+1):
        y += nb(i,T)*Cu_Excrected_house(i,T)
    return y
                          
def Zn_Litter(t,T,MP,LightWeight):
    y = Zn_Beddding
    for i in range(1,Nhours+1):
        y += nb(i,T)*Zn_Excrected_house(i,T)
    return y                   

def N_Litter(t,T,MP,LightWeight):
    y = N_Bedding
    for i in range(1,Nhours+1):
        y += nb(t,T,MP,LightWeight)*N_Excrected_house(t,T,MP,LightWeight)-NH3_Litter(t,T,MP,LightWeight)-N2O_Litter(t,T,MP,LightWeight)-N2_Litter(t,T,MP,LightWeight)
    return y

def DM_Litter(t,T,MP,LightWeight):
    y = DM_Bedding
    for i in range(1,Nhours+1):
        y += nb(t,T,MP,LightWeight)*DM_Excrected_house(t,T,MP,LightWeight)-2*(12/44)*CO2_Litter(t,T,MP,LightWeight)-2*(12/16)*CH4_Litter(t,T,MP,LightWeight)                 
    return y
                          
"""Outdoor run soil"""

def Water_Litter(t,T,MP,LightWeight):
    y = Water_Bedding
    for i in range(1,Nhours+1):
        y += nb(t,T,MP,LightWeight)*Water_Excrected_house(t,T,MP,LightWeight)+WaterMetabolicLitter(t,T,MP,LightWeight)-WaterEvapLitter(t,T,MP,LightWeight)              
    return y

def Mass_Litter(t,T,MP,LightWeight):
    return DM_Litter(t,T,MP,LightWeight)+Water_Litter(t,T,MP,LightWeight)

def NH3_outdoor(t,T,MP,LightWeight):
    return nb(t,T,MP,LightWeight)*N_Excrected_house(t,T,MP,LightWeight)*EF_NH3_outdoor

def N2O_outdoor(t,T,MP,LightWeight):
    return nb(t,T,MP,LightWeight)*N_Excrected_outdoor(t,T,MP,LightWeight)*EF_N2O_outdoor

def N2_outdoor(t,T,MP,LightWeight):
    return nb(t,T,MP,LightWeight)*N_Excrected_outdoor(t,T,MP,LightWeight)*EF_Ntot_outdoor - NH3_outdoor(t,T,MP,LightWeight)-N2O_outdoor(t,T,MP,LightWeight)

def CO2_outdoor(t,T,MP,LightWeight):
    return 0.05*nb(t,T,MP,LightWeight)*DM_Excrected_outdoor(t,T,MP,LightWeight)*44/12

def Water_Evap_outdoor(t,T,MP,LightWeight):
    return 0.7*nb(t,T,MP,LightWeight)*Water_Excrected_outdoor(t,T,MP,LightWeight)

def CH4_outdoor(t,T,MP,LightWeight):
    return nb(t,T,MP,LightWeight)*OM_Excrected_outdoor(t,T,MP,LightWeight)*3.62*10**(-3)


'''Soil'''

def N_Soil(t,T,MP,LightWeight):
    y = DM_Bedding
    for i in range(1,Nhours+1):
        y += nb(t,T,MP,LightWeight)*N_Excrected_outdoor(t,T,MP,LightWeight)-NH3_outdoor(t,T,MP,LightWeight)-N2O_outdoor(t,T,MP,LightWeight)-N2_outdoor(t,T,MP,LightWeight)                  

def DM_Soil(t,T,MP,LightWeight):
    y = DM_Bedding
    for i in range(1,Nhours+1):
        y += nb(t,T,MP,LightWeight)*DM_Excrected_outdoor(t,T,MP,LightWeight)-2*(12/44)*CO2_outdoor(t,T,MP,LightWeight)-2*(12/16)*CH4_outdoor(t,T,MP,LightWeight)                  
    return y
    
def Water_Soil(t,T,MP,LightWeight):
    y = 0
    for i in range(1,Nhours+1):
        y += nb(t,T,MP,LightWeight)*Water_Excrected_outdoor(t,T,MP,LightWeight)-Water_Evap_outdoor(t,T,MP,LightWeight)                  
    return y



Temps = np.arange(0,Nhours + 1)
Litter_Age = 0
LW = np.zeros(Nhours + 1)
H = np.zeros(Nhours + 1)
W = np.zeros(Nhours + 1)
T_in = np.zeros(Nhours + 1)   
Nb = np.zeros(Nhours + 1)
NH3_emission = np.zeros(Nhours + 1)
N2O_emission = np.zeros(Nhours + 1)
N2_emission = np.zeros(Nhours + 1)

LW[0] = LW1
W[0] = Water_house_0
H[0] = 0
T_in[0] = T_indoor_0
Nb[0] = ni                          # Pas besoin d'initialiser pour les émisions, elles valent déjà 0 pour i = 0

for i in range (Nhours + 1):
    
    age = Age(i-1)    
    exp1 = np.exp(-B*(age-Age1))
    exp2 = np.exp(-B*(Age2-Age1))
    num = exp1 / (1 - exp2)
    log_part = safelog(LW2 / LW1)
    pow_part = (LW2 / LW1) ** ((-exp2 + exp1) / (-1 + exp2))
    
    LWG = ME(i-1,T_in[i-1],MP,LW[i-1]) * CP(i-1,T_in[i-1],MP,LW[i-1]) * ETemperature(i-1,T_in[i-1],MP,LW[i-1]) * LimitingAA(i-1,T_in[i-1],MP,LW[i-1]) * LW2 * (B/24) * num * log_part * pow_part
    
    LW[i] = LW[i-1] + LWG
    
    H[i] = H[i-1] +nb(i-1,T_in[i-1],MP,LW[i-1])*HeatSensibleBroiler(i-1,T_in[i-1],MP,LW[i-1]) + HeatSensibleLitter(i-1,T_in[i-1],MP,LW[i-1])  + HeatHeating(i-1,T_in[i-1],MP,LW[i-1]) - HeatLossesWalls(i-1,T_in[i-1],MP,LW[i-1]) - HeatVentilation(i-1,T_in[i-1],MP,LW[i-1]) - HeatCooling(i-1,T_in[i-1],MP,LW[i-1])
    
    T_in[i] = np.clip( T_in[i-1] + H[i-1]/(V_house*1.2*1010),0,373.15)
    
    W[i] = W[i-1] + nb(i-1,T_in[i-1],MP,LW[i-1])*WaterEvapBroiler_house(i-1,T_in[i-1],MP,LW[i-1]) + WaterEvapLitter(i-1,T_in[i-1],MP,LW[i-1]) + WaterHeating(i-1,T_in[i-1],MP,LW[i-1]) + WaterCooling(i-1,T_in[i-1],MP,LW[i-1]) - WaterVentilation(i-1,T_in[i-1],MP,LW[i-1])
    
    Nb[i] = nb(i,T_in[i],MP,LW[i])

    #NH3_emission[i] = NH3_Litter(i,T_in[i],MP,LW[i],Litter_Age,bell) + NH3_outdoor(i,T_in[i],MP,LW[i-1])

   # N2O_emission[i] = N2O_Litter(i,T_in[i],MP,LW[i-1],Litter_Age,bell) + N2O_outdoor(i,T_in[i],MP,LW[i-1])

    #N2_emission[i] = N2_Litter(i,T_in[i],MP,LW[i-1],Litter_Age,bell) + N2_outdoor(i,T_in[i],MP,LW[i-1])
    
    
#plt.plot(Temps,Nb)
plt.plot(Temps,T_in)
#plt.plot(Temps,LW)
#plt.plot(Temps,H)
#print(print(H[0]),print(H[1]),print(H[2]))


plt.show()
