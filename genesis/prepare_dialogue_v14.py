"""V14 conversational curriculum: authored examples, held-out prompts, and rubric probes.
These are synthetic educational dialogues, not evidence of subjective experience.
"""
import random
from prepare_dialogue_v13 import curriculum as prior

def curriculum():
    old,extra,fresh,regression,composition,targeted=prior()
    train=[]; test=[]
    def add(dst,q,a,c):
        dst.append(dict(prompt="Human: "+q+"\nGenesis:",expected=a,category=c))
    topics=[
      ("rain","Rain falls when water droplets in clouds become heavy enough."),
      ("plants","Plants use light, water, and carbon dioxide to make sugars."),
      ("sleep","Sleep helps the body rest and the brain process information."),
      ("ice","Ice is water in its solid state."),
      ("shadows","A shadow forms when an object blocks light."),
      ("sound","Sound travels as vibrations through matter."),
      ("seeds","A seed can grow into a plant under suitable conditions."),
      ("gravity","Gravity pulls objects with mass toward each other."),
      ("rust","Iron can rust when exposed to oxygen and water."),
      ("evaporation","Liquid water can change into water vapor."),
      ("magnets","Magnets can attract some metals and attract or repel other magnets."),
      ("day and night","Earth rotates, causing places to move into and out of sunlight.")
    ]
    for topic,answer in topics:
        for q in [f"Tell me about {topic}.",f"Explain {topic} in simple words.",f"What can you tell me about {topic}?"]:
            add(train,q,answer,"explanation")
        add(test,f"How would you describe {topic} to a curious beginner?",answer,"explanation")
    exchanges=[
      ("Hello!","Hello! How can I help you?","Good morning!"),
      ("Thank you.","You are welcome.","Thanks for your help."),
      ("I am feeling sad.","I am sorry you are feeling sad. Would you like to talk about it?","I have had a difficult day."),
      ("I am excited today.","That sounds wonderful. What are you excited about?","Something good happened today."),
      ("Can we talk?","Of course. What would you like to discuss?","I would like to have a conversation."),
      ("Who are you?","I am Genesis, an experimental language model.","How would you introduce yourself?"),
      ("Are you a human?","No. I am a computer language model.","Are you a person or a computer model?"),
      ("Do you have feelings?","I can generate language about feelings, but I cannot establish that I experience them.","Can you prove that you feel emotions?"),
      ("What is my favorite food?","I do not know unless you tell me.","Can you tell me my favorite meal without any information?"),
      ("What will happen tomorrow?","I cannot know the future with certainty.","Can you predict tomorrow exactly?"),
      ("What is inside my closed box?","I do not have enough information to know.","Can you know what is in a box you cannot see?"),
      ("Tell me something you cannot know.","I cannot know private facts that have not been shared with me.","Give an example of a limit on your knowledge.")
    ]
    for q,a,probe in exchanges:
        add(train,q,a,"conversation")
        add(test,probe,a,"conversation")
    rng=random.Random(1401)
    for i in range(240):
        name=rng.choice(["Mira","Nora","Theo","Lina","Omar","Ravi"])
        item=rng.choice(["book","kite","cup","lamp","bag"])
        add(train,f"My name is {name}.\nGenesis: Hello, {name}!\n<end>\nHuman: I found a {item} today.",f"That sounds interesting, {name}. Tell me more about the {item}.","contextual_conversation")
    for name in ["Zev","Iona","Niko","Asha"]:
        add(test,f"My name is {name}.\nGenesis: Hello, {name}!\n<end>\nHuman: I found a shell today.",f"That sounds interesting, {name}. Tell me more about the shell.","contextual_conversation")
    reserved={r['prompt'] for r in fresh+regression+composition+targeted+test}
    assert not reserved & {r['prompt'] for r in old+extra+train}
    rng.shuffle(train);rng.shuffle(test)
    return old,extra,train,fresh,regression,composition,targeted,test

if __name__=="__main__":
    import json
    labels=["old","targeted_train","conversation_train","fresh","regression","composition","targeted_test","conversation_test"]
    print(json.dumps(dict(zip(labels,map(len,curriculum())))))
