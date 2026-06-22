from plantuml import PlantUML

# Initialize the PlantUML server (uses the free public server by default)
pl = PlantUML(url='http://www.plantuml.com/plantuml/img/')

# Define your UML structure using PlantUML text syntax
uml_code = """
@startuml
skinparam classAttributeIconSize 0

class Vehicle {
    +String brand
    +void honk()
}

class Car {
    +int doors
    +void drive()
}

class Bicycle {
    +boolean hasBasket
}

Vehicle <|-- Car
Vehicle <|-- Bicycle

@enduml
"""

# Generate and save the image
try:
    image_data = pl.processes(uml_code)
    with open("uml_diagram.png", "wb") as f:
        f.write(image_data)
    print("UML diagram successfully generated as 'uml_diagram.png'!")
except Exception as e:
    print(f"Error generating diagram: {e}")