from ncmc import NCMCInstance
from titration_data import *
from openmm import *





if __name__ == "__main__":
    titrationManager = TitrationManager()
    titrationManager.addTitrationSite()
    titrationManager.getNumTitrationSite()
    
    
    instance = NCMCInstance()
    instance.setTitrationSite(titrationManager.getTitrationSite(0))
    instance.run()