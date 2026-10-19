import math
import random

from bereshit import Vector3
from bereshit.addons.PPO import Agent
from bereshit.addons.PPO.essentials import GoalReach


class MoveToGoal(Agent):
    def __init__(self, goal):
        super(MoveToGoal, self).__init__()
        self.success = 0
        self.episodes = 0
        self.speed = 120
        self.goal = goal

    def attach(self, parent):
        self.bodyParts = parent.get_all_children_physics()
        for bodypart in self.bodyParts:
            if bodypart.name != "feet":
                bodypart.add_component(GoalReach(self))

        self.servos = parent.search_by_component("Servo")
        self.hip1 = parent.search_by_name("hip2")[0]
        self.hip2 = parent.search_by_name("hip2")[1]
        self.hip = parent.search_by_name("hip_bone")[0]
        self.feets = parent.search_by_name("feet")

    def get_distance(self):
        dis1 = (self.feets[0].transform.local_position - self.goal.transform.local_position).magnitude()
        dis2 = (self.feets[1].transform.local_position - self.goal.transform.local_position).magnitude()
        dis3 = (self.hip.transform.local_position - self.goal.transform.local_position).magnitude()
        dis = max(dis1,max(dis2, dis3))

        return dis

    def OnEpisodeBegin(self):
        self.parent.reset_to_default()
        self.goal.reset_to_default()
        self.parent.transform.local_position += Vector3(random.uniform(-10, 10), 0, random.uniform(-10, 10))
        self.parent.transform.local_position = Vector3(0, 0, 0)
        self.goal.transform.local_position += Vector3(random.uniform(-10, 10), 0, random.uniform(-10, 10))
        self.goal.transform.local_position = Vector3(-50,14,0)
        self.start_dis = self.get_distance()
        self.last_distance = self.start_dis
        self.min_dis = self.start_dis
        self.past_steps = 0
        self.episodes += 1

    def add_observations(self):
        torso = self.hip

        # Main body state
        # self.add_observation(torso.Rigidbody.velocity)
        self.add_observation(torso.Rigidbody.angular_velocity)
        self.add_observation(torso.transform.quaternion)

        # Joint state
        for servo in self.servos:
            self.add_observation(servo.ServoController.get_current_angle())
            self.add_observation(servo.ServoController.get_target_angle())

        # Foot contact
        for foot in self.feets:
            self.add_observation(
                float(foot.BoxCollider.enter or foot.BoxCollider.stay)
            )

    def move(self, actions, dt):
        for i, servo in enumerate(self.servos):
            servo.ServoController.move(actions[i] * self.speed, dt)

    def addRewardByDistance(self):
        distance = self.get_distance()
        reward = (self.last_distance - distance)
        self.add_reward(reward)
        self.last_distance = distance

    def addShapeReward(self):
        for foot in self.feets:
            if foot.BoxCollider.enter or foot.BoxCollider.stay:
                velocity = foot.Rigidbody.velocity
                sliding_speed = math.sqrt(
                    velocity.x ** 2 + velocity.z ** 2
                )
                self.add_reward(-0.002 * sliding_speed)

    def check(self):
        if self.hip.transform.position.y >= 16:
            self.add_reward(-3)
            self.end_episode()

        if self.last_distance < self.min_dis:
            self.min_dis = self.last_distance
            self.past_steps = 0
        else:
            self.past_steps += 1

        if self.past_steps > 100:
            self.end_episode()

    def Update(self, dt):
        self.check()
        self.add_observations()
        actions = self.get_continuous_actions()
        self.move(actions, dt)
        self.addRewardByDistance()
        if self.trainer.learn_if_ready():
            if self.episodes != 0:
                print(self.success/self.episodes)
            self.episodes = 0
            self.success = 0