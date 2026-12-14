Okay, so the issue is that we're trying to not re make a DDS but we are trying to manage the execution of a VLA policy whislt designing for future with different models etc etc.

For example if a user was asked to up the frame rate or add another model that feeds sensor info into a new model. Our design would require a completely new re-design.

I can't think of another structure like a graph that gives the flexibility we need. I think they all end up in some form of graph.

With that in mind - we are implementing a graph with a particularly narrow scope that should be easily editable and usable. We're going for deterministic inference loops for VLA, S1/S2 etc whilst still being able to compose many types of loops.

Studio however, wants to use the runtime for its own purpose - a user interface. So that means it needs to open user interfaces, record data whilst teleop, interrupt rollouts to takeover with teleop etc etc. Basically it's almost trying to replicate a DDS where information is available everywhere and they can plug in and unplug sources for whatver use. Basically GLOBAL control. Runtime doesn't want this but should support some of it.

The main problem with runtime is that it's design for studio, this is a problem as we want runtime to be re-usable in many places. We need to be able to use it on it's own to control a robot and also in a wider system like as a Node in a ROS system.

To do this we need some re-usable focused classes - RobotRuntime, PolicySource and SharedCamera are all a bit confused at the moment, all of them partially do a thing but some custom logic is packed in there which relies on them working together.

So, we need a way for the runtime to be:

1. Monitorable: camera sources can be used by studio, runtime or just runtime or something else.
2. Interceptable: We may need some logic here, say we have a VLA source of actions - then we have to switch to a teleop source. How do we do taht.

The pillars that we want to use are 1. Runtime 2. GraphExecutor 3. Graph 4. Node and 5. InferenceModel

What I want to do is use the api.md design but describe more hwo the integration with studio is going to work. We can't make a DDS system - it's too heavy and not what we need. Runtime.vla or Runtime.s1s2 or Runtime.navigation would be really cool but also users may need to use their own Runtime.custom(graph).

In the document you create (a runtime-graph.md) we need some sectiosn.

1. describe the use of runtime with the pillars and what they do. I want a class like description for each one, use a diagram to show how they connect.
2. how users will easily use a normal Runtime.vla. Then show under the hood what it's doing with timing et
3. Studio integration: this monitorable and interceptableness will probably have to be mnaaged by starting seperate graphs and using sharedCamera or a graph with a teleop / action source node which can be changed midway through.

Please also give your senior dev review of the proposed implementation.
