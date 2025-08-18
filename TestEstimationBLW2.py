# Ce code a été réalisé par Lucas Renault, dans le cadre d'un stage au sein de l'UMR MISTEA de l'institut INRAE de Montpellier à l'été 2025

# Références : Frédéric Legrand, url --> https://www.f-legrand.fr/scidoc/docmml/numerique/optimisation/moindrecarre/moindrecarre.html



import numpy as np
import matplotlib
matplotlib.use("TkAgg")  # backend non interactif (pas de fenêtre GUI)
import matplotlib.pyplot as plt

from ModuleTestEstimation import LW_model, dLW_dB, dLW_dLW2, Test_moindre_carre_non_lineaire_gradient_LW, Age, safedvd, safelog, safeexp


# Dans ce code, notre objectif est de vérifier s'il est possible d'estimer le paramètres B de croissance de la fonction de Gompertz qui modélise le poids des 
# volailes au cours du temps, ainsi que le paramètre LW2 qui définit la masse moyenne à l'abattage des volailles. On utilise la méthode des moindres carrées, on calculant le minimum de la fonction erreur par descente de gradient.
# On procède en calculant des valeurs de poids à des temps au hasard pour une Gompertz avec un B = B0 fixé arbitraiement que l'on cherchera à estimer par la suite.

Age1 = 2
Age2 = 35
LW1 = 0.03

Bstart = 0.2
LW2start = 2

N = 50
h = 0.001
eps = 0.01    
Nhours = (Age2 - Age1)*24
sigmas = np.ones(Nhours + 1)

B0 = 0.1                         # On selectionne des valeurs arbitraires des paramètres
LW2_0 = 2.7


# (N, sigmas, LW2start, Bstart, B0, LW2_0, LW1, Age1, Age2, h, eps) sont les paramètres à attribuer à la fonction (moindre_carre_non_lineaire_gradient_LW).
# Voir le fichier "module1.py" pour plus de détails.

Parameters = Test_moindre_carre_non_lineaire_gradient_LW(N, sigmas, LW2start, Bstart, B0, LW2_0, LW1, Age1, Age2, h, eps)


Temps = np.arange(0,Nhours + 1)        # On définit l'intervalle de temps de notre fonction pour la tracer

fig, axs = plt.subplots(2)

axs[0].set(xlabel = 'Temps(s)', ylabel = 'BW(kg)')
axs[1].set(xlabel = "Nombre d'itérations", ylabel = 'Fonction erreur')
axs[0].plot(Temps,LW_model(LW1,Parameters[0],2,35,Parameters[1],Temps))
axs[0].scatter(Parameters[4], Parameters[3], s = 5, color = 'red')
axs[1].plot(Parameters[2])
plt.show()
