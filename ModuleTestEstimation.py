# Ce code a été réalisé par Lucas Renault, dans le cadre d'un stage au sein de l'UMR MISTEA de l'institut INRAE de Montpellier à l'été 2025

# Références : Frédéric Legrand, url --> https://www.f-legrand.fr/scidoc/docmml/numerique/optimisation/moindrecarre/moindrecarre.html


import numpy as np
import matplotlib
matplotlib.use("TkAgg")  # backend non interactif (pas de fenêtre GUI)
import matplotlib.pyplot as plt
import random  as rd

# Fonctions usuelles modifiées pour éviter les erreurs :

def safedvd(a, b, eps=1e-12):
    return a / (b + eps * np.sign(b))  # évite la division par zéro

def safelog(x, eps=1e-12):
    return np.log(np.maximum(x, eps))  # évite log(0)

def safeexp(x):
    return np.exp(np.clip(x, -700, 700))  # évite les overflows dans np.exp


# Fonctions propres au problème : 

def Age(t,Age1):                         # Age des volailles en jours
    return Age1 + t/ 24


def LW_model(LW1,LW2,Age1,Age2,B,t):          # Fonction qui renvoie le poids vif des volailles, ici c'est la fonction modèle dont on cherche à estimer les paramètres.
    
    return LW2*safeexp(safelog(LW2 / LW1)*safedvd((-safeexp(-B*(Age2-Age1)) + safeexp(-B*(Age(t,Age1)-Age1))), (-1 + safeexp(-B*(Age2-Age1)))))



def dLW_dB(LW1_,LW2_,Age1,Age2,B_,t):            # On définit ici la dérivéé partielle de (LW) par rapport à (B)
    exp1 = safeexp(-B_*(Age(t,Age1)-Age1))
    exp2 = safeexp(-B_*(Age2-Age1))
    
    return LW_model(LW1_,LW2_,Age1,Age2,B_,t)*safedvd(((Age1-Age(t,Age1))*exp1+(Age2-Age1)*exp2)*(exp2-1)+(exp2-exp1)*(Age2-Age1)*exp2,(exp2 - 1)**2)


def dLW_dLW2(LW1_,LW2_,Age1,Age2,B_,t):          # On définit ici la dérivéé partielle de (LW) par rapport à (B)
    exp1 = safeexp(-B_*(Age(t,Age1)-Age1))
    exp2 = safeexp(-B_*(Age2-Age1))

    return LW_model(LW1_,LW2_,Age1,Age2,B_,t)*(1 + safedvd(exp1 - exp2,-1 + exp2))/LW2_

# Fonction qui retourne les valeurs estimées des paramètres B et LW2 de la fonction LW

def Test_moindre_carre_non_lineaire_gradient_LW(N, sigmas, LW2start, Bstart, B0, LW2_0, LW1, Age1, Age2, h, eps):
    
    # (N) est le nombre de fausses "mesures expérimentales" calculées.
    # (sigmas) est un array de (N) valeurs correspondant aux incertitudes des "mesures expérimentales".
    # (Bstart) et (LW2start) sont les valeurs initiales des paramètres à estimer pour l'algorithme itératif de descente de gradient.
    # (B0) et (LW2_0) sont les paramètres que l'on fixe pour calculer les fausses "mesures expérimentales", ce sont des valeurs que nous cherchons à approcher avec cette algorithme.
    # (LW1), (Age1) et (Age2) sont des paramètres fixés, il n'est pas l'objet d'une tentative d'estimation, on les considère connu.
    # (h) correspond à la taille des pas de descente du gradient à chaque itération, il se doit d'être assez petit selon la valeur de eps pour que l'algorithme converge, 
    # mais pas trop petit, sinon l'algorithme va prendre trop de temps pour converger.  
    # La valeur de (eps) choisie determine la précision souhaitée de l'estimation des paramètres.
    
    Nhours = (Age2-Age1)*24             # Durée où sera définie la fonction LW (période où les volailles vivent dans l'enclos).
    Epsilon = np.zeros(N)               # Initialisation des tableaux de valeurs pour les faux points expérimentaux que l'on calcule au préalable.
    Fake_measures = np.zeros(N)
    Fake_results = np.zeros(N)
    p = np.zeros(N)                    


    for i in range (N):
        
        B_ = Bstart                          # B_ et LW2_ sont les variables qui vont prendre les valeurs des paramètres à estimer jusqu'à convergence,
        LW2_ = LW2start                      # on les initialise.
        eps2 = eps**2                           
        p[i] = rd.uniform(0,Nhours + 1)                      # On pose des points de temps au "hasard" uniformément sur l'intervalle de vie en enclos des poulets.
        Epsilon[i] = rd.gauss(0,0.05)                            # On produit des bruits gaussiens à chaque temps.
        Fake_measures[i] = LW_model(LW1,LW2_0,Age1,Age2,B0,p[i])        # On calcule les valeurs renvoyés par BW avec son paramètre B0 fixé en chaque points p[i].
        Fake_results[i] = Fake_measures[i] + Epsilon[i]    # On ajoute les bruits aux valeurs calculées.

    list_B = []              # On crée des listes vides qui seront ensuites remplies au cours des itérations.
    list_LW2 = []
    list_e = []

    iteration = True
    while iteration :
        de_dB = 0           # On fixe à 0 la fonction erreur et son gradient.
        de_dLW2 = 0
        e = 0
        
        print("B =", B_, "LW2 =", LW2_)         # Les valeurs de B_ et de LW2_ s'affichent au fur et à mesure des itérations.

        for i in range(N):                                                    # On créee une boucle qui calcule la fonction erreur ses dérivées partielles pour les paramètres de l'itération 
            ecart = Fake_results[i]-LW_model(LW1,LW2_,Age1,Age2,B_,p[i])      # en cours.
            e += ecart**2/sigmas[i]**2
            z = -2*ecart/sigmas[i]**2
            de_dB += z*dLW_dB(LW1,LW2_,Age1,Age2,B_,p[i])
            de_dLW2 += z*dLW_dLW2(LW1,LW2_,Age1,Age2,B_,p[i])

        B_ += - h*de_dB                      # On calcule les nouvelles valeurs des variables (B_) et (LW2_)
        
        LW2_ += - h*de_dLW2
        
        B_ = np.clip(B_,1e-6,5)            # On cloisonne les valeurs possibles de (B_) et (LW_) dans un intervalle raisonnable pour guider la convergence de l'algoritme.
        LW2_ = np.clip(LW2_,1,20)
        
        list_B.append(B_)                  # On ajoute les valeurs des paramètres actualisés dans la leur liste, de même pour la foncrion erreur.
        list_LW2.append(LW2_)
        list_e.append(e)
        
        if h*(de_dB**2+de_dLW2**2) < eps2 :     # On effectue un teste pour déterminer si l'on peut arreter l'algorithme et garder les dernières valeurs estimées de nos paramètres.
            iteration = False                   # Pour cela, on compare la norme du gradient de la fonction erreur au epsilon choisi.
    return LW2_, B_, list_e, Fake_results, p
