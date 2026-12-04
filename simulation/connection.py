import os
import sys
import glob

try:
    sys.path.append(glob.glob('./carla/carla-*%d.%d-%s.egg' % (
        sys.version_info.major,
        sys.version_info.minor,
        'win-amd64' if os.name == 'nt' else 'linux-x86_64'))[0])
except IndexError:
    print('Couldn\'t import Carla egg properly')

import carla
from simulation.settings import PORT, TIMEOUT, HOST

class ClientConnection:
    def __init__(self, town):
        self.client = None
        self.town = town

    def setup(self):
        try:

            # Connecting to the  Server
            self.client = carla.Client(HOST, PORT)
            self.client.set_timeout(TIMEOUT)
            self.world = self.client.load_world(self.town)
            self.world.set_weather(carla.WeatherParameters.CloudyNoon)
            return self.client, self.world

        except Exception as e:
            print(
                'Failed to make a connection with the server: {}'.format(e))
            self.error()
            raise

    # Prints client/server versions and only warns about a mismatch if they really differ
    def error(self):
        try:
            client_version = self.client.get_client_version()
            print("\nClient version: {}".format(client_version))
            server_version = self.client.get_server_version()
            print("Server version: {}\n".format(server_version))
            if client_version != server_version:
                print("There is a Client and Server version mismatch! Please install or download the right versions.")
        except Exception as e:
            print("Could not read the server version (is CarlaUE4.exe running and fully loaded?): {}".format(e))
