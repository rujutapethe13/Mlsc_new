import numpy as np
import skfuzzy as fuzz
from skfuzzy import control as ctrl

# Fuzzy Variables
temperature = ctrl.Antecedent(np.arange(0, 41, 1), 'temperature')
humidity = ctrl.Antecedent(np.arange(0, 101, 1), 'humidity')
fan_speed = ctrl.Consequent(np.arange(0, 101, 1), 'fan_speed')

# Membership Functions
for name, points in {'low':[0,0,20], 'medium':[15,25,35], 'high':[30,40,40]}.items():
    temperature[name] = fuzz.trimf(temperature.universe, points)

for name, points in {'low':[0,0,40], 'medium':[30,50,70], 'high':[60,100,100]}.items():
    humidity[name] = fuzz.trimf(humidity.universe, points)

for name, points in {'slow':[0,0,40], 'medium':[30,50,70], 'fast':[60,100,100]}.items():
    fan_speed[name] = fuzz.trimf(fan_speed.universe, points)

# Rules
rules = [
    ctrl.Rule(temperature['low'] & humidity['low'], fan_speed['slow']),
    ctrl.Rule(temperature['medium'] | humidity['medium'], fan_speed['medium']),
    ctrl.Rule(temperature['high'] | humidity['high'], fan_speed['fast'])
]

fan = ctrl.ControlSystemSimulation(ctrl.ControlSystem(rules))

# Input
fan.input['temperature'] = float(input("Enter Temperature (°C): "))
fan.input['humidity'] = float(input("Enter Humidity (%): "))
fan.compute()

# Output
speed = fan.output['fan_speed']
print("\nCalculated Fan Speed = {:.2f}%".format(speed))

if speed < 35:
    print("Decision: Fan operates at SLOW speed.")
elif speed < 70:
    print("Decision: Fan operates at MEDIUM speed.")
else:
    print("Decision: Fan operates at FAST speed.")