import type { MethodId } from "../types";

export interface GlossaryTerm {
  term: string;
  definition: string;
}

export interface ModelPageContent {
  id: MethodId;
  /** One plain sentence: what this method is. */
  tagline: string;
  /** A beginner analogy that makes the idea click. */
  analogy: { title: string; body: string };
  /** Step-by-step of what actually happens, in order. */
  howItWorks: string[];
  /** The machine-learning concept this method teaches. */
  concept: {
    heading: string;
    body: string[];
    terms: GlossaryTerm[];
  };
  strengths: string[];
  weaknesses: string[];
  /** How it was built and measured in this project. */
  inThisLab: string[];
}

export const MODEL_PAGES: Record<MethodId, ModelPageContent> = {
  hsv: {
    id: "hsv",
    tagline: "A hand-written colour-and-brightness rule. Nothing is learned from data.",
    analogy: {
      title: "A bouncer with a checklist",
      body: "Picture a bouncer at a door holding a short checklist: Is the light bright? Is it the right colour? Is there a soft glow around it? If every box is ticked, the LED is ON. HSV does exactly this, but with numbers instead of a clipboard.",
    },
    howItWorks: [
      "Convert the picture from RGB to HSV, which separates Hue (what colour), Saturation (how vivid) and Value (how bright). Splitting 'colour' from 'brightness' makes the rules much easier to write.",
      "Look at the small region where the LED lives and measure its brightness against the local background, so a dim photo and a bright photo are judged fairly.",
      "Apply three simple tests: is it bright enough, is the hue in the expected range, and is there a glow halo around the spot?",
      "If the tests pass, report ON with a confidence score; otherwise OFF. You can read the exact rule that produced the answer.",
    ],
    concept: {
      heading: "What you're learning: thresholding & classical computer vision",
      body: [
        "Before machine learning, computer vision worked by writing explicit rules about pixel values. A threshold is just a cut-off: 'if brightness is above X, call it on.' HSV is a colour space that makes those rules easier, because it keeps colour and brightness apart.",
        "The important point: nothing is trained. You, the engineer, choose the numbers. That makes the method tiny, instant and fully explainable — but it only works when you can actually describe the signal with rules. The moment the real world gets messy, hand-written rules start to crack, which is exactly why the next methods exist.",
      ],
      terms: [
        { term: "Pixel", definition: "The smallest dot in an image, stored as a colour value." },
        {
          term: "Colour space (RGB / HSV)",
          definition: "Different ways to write a colour as numbers. HSV separates hue, vividness and brightness.",
        },
        { term: "Threshold", definition: "A cut-off value that turns a measurement into a yes/no decision." },
        {
          term: "Classical CV",
          definition: "Computer vision by hand-written rules, with no training data involved.",
        },
      ],
    },
    strengths: [
      "No training data and no model to store.",
      "Runs in well under a millisecond on any hardware.",
      "Fully explainable: the decision is a rule you can read.",
      "Perfect when the signal really is 'a specific colour is lit'.",
    ],
    weaknesses: [
      "You must tune every number by hand.",
      "Glare, reflections and odd white balance easily fool it.",
      "It cannot learn from its mistakes.",
      "New colours or devices mean re-tuning the rules.",
    ],
    inThisLab: [
      "Combines a brightness-vs-background test, a hue/colour bonus and a glow check.",
      "Zero trainable parameters — only a handful of thresholds in a config file.",
      "Benchmark accuracy ≈ 64% on the varied synthetic test split.",
    ],
  },

  template: {
    id: "template",
    tagline: "Compare each image to an averaged 'ON' photo and 'OFF' photo, and pick the closer one.",
    analogy: {
      title: "Spot the difference",
      body: "Keep two reference photos on your desk: one of the LED clearly on, one clearly off. For any new photo, ask a simple question — which reference does it look more like? Whichever it resembles more wins.",
    },
    howItWorks: [
      "During setup, average many labelled ON crops into a single 'ON template', and many OFF crops into an 'OFF template'. Averaging cancels random noise and leaves the typical look.",
      "For a new image, line it up on the same fixed region the templates came from.",
      "Measure how different the image is from each template (a matched-filter difference score).",
      "Choose the closer template. The size of the gap between the two scores becomes the confidence.",
    ],
    concept: {
      heading: "What you're learning: template matching & using data",
      body: [
        "Instead of rules on single pixels, we now compare whole patches against reference images. This is your first taste of using data: the templates are built from the training examples, not invented by hand.",
        "But there is still no real 'model' — just two stored average pictures. Because one averaged look can't possibly cover every angle and lighting, template matching only holds up when the camera and framing never move. That limitation is what pushes us toward models that genuinely learn.",
      ],
      terms: [
        { term: "Template", definition: "A reference image you compare new images against." },
        {
          term: "Matched filter",
          definition: "A score for how strongly a patch matches a reference pattern.",
        },
        {
          term: "Train split",
          definition: "The portion of labelled data used to build the method — here, to average the templates.",
        },
      ],
    },
    strengths: [
      "Extremely fast and simple.",
      "Uses real data, so it beats blind guessing.",
      "No GPU and almost no memory.",
      "Ideal for a locked-down inspection fixture.",
    ],
    weaknesses: [
      "Assumes a fixed camera and a fixed region.",
      "One averaged image can't represent many angles or lightings.",
      "Accuracy collapses as soon as the scene varies.",
    ],
    inThisLab: [
      "Builds ON/OFF templates by averaging crops from the train split.",
      "Scores a new image by its difference from each template.",
      "Benchmark accuracy ≈ 56% on the varied test split — it only shines on fixed scenes.",
    ],
  },

  knn: {
    id: "knn",
    tagline: "Learn by remembering labelled examples, then let the most similar ones vote.",
    analogy: {
      title: "Ask your neighbours",
      body: "To decide whether a new crop is ON or OFF, find the examples you've already seen that look most similar, and let them vote. If most of your fifteen closest look-alikes were ON, you're probably ON too.",
    },
    howItWorks: [
      "Turn each image into a short list of numbers — features — that summarise the colour and brightness of a 64×64 crop.",
      "Store every training example's features together with its ON/OFF label. That storing is the entire 'training'.",
      "For a new image, compute its features and find the k = 15 closest stored examples by distance.",
      "The majority label among those neighbours wins, and how lopsided the vote is becomes the confidence.",
    ],
    concept: {
      heading: "What you're learning: supervised learning & features",
      body: [
        "This is your first real machine-learning model. Supervised learning means learning from labelled examples — and KNN's 'training' is simply memorising them.",
        "The key skill here is feature engineering: deciding which numbers describe an image well. Good features make similar images land near each other, so the neighbour vote is easy; poor features scatter them and confuse the vote. There is no heavy maths and no GPU, yet KNN captures patterns that hand-written rules miss.",
      ],
      terms: [
        { term: "Supervised learning", definition: "Learning a task from examples that are already labelled with the answer." },
        { term: "Feature / feature vector", definition: "A short list of numbers that describes an input." },
        { term: "Distance", definition: "A measure of how far apart two feature vectors are." },
        { term: "k", definition: "How many nearest neighbours are allowed to vote." },
        { term: "Feature engineering", definition: "Choosing, by hand, which features best describe the data." },
      ],
    },
    strengths: [
      "Learns from data but needs no backprop and no accelerator.",
      "Retrains instantly — just add more labelled examples.",
      "Works well even with only a few hundred labels.",
      "Comfortably beats hand-tuned rules.",
    ],
    weaknesses: [
      "Must keep every training example in memory.",
      "Lookup slows down as the dataset grows.",
      "Only as good as the hand-picked features.",
      "Answers ON/OFF but never where the LED is.",
    ],
    inThisLab: [
      "Colour and brightness features over a 64×64 crop, with k = 15 neighbours.",
      "Validation accuracy 0.712 after a quick, CPU-only fit.",
      "Best traditional method on the benchmark at ≈ 73% accuracy.",
    ],
  },

  cnn: {
    id: "cnn",
    tagline: "A small neural network that learns its own features from the pixels.",
    analogy: {
      title: "A stack of pattern-detectors that teach themselves",
      body: "Instead of you choosing the features, the network invents them. Its early layers spot simple things like edges and bright blobs; later layers combine those into 'this really looks like a lit LED'. It gets better by looking at its own mistakes and nudging itself a little each time.",
    },
    howItWorks: [
      "Resize the image to 64×64 and normalise the pixel values so training is stable.",
      "Pass it through three convolution blocks. Each block slides small learnable filters over the image to detect patterns, then shrinks the image and grows the number of feature channels.",
      "Average the final feature maps into one compact vector (global average pooling).",
      "A final layer turns that vector into two scores, and softmax converts them into a probability of ON.",
      "To train, compare each prediction to the true label, measure the error (the loss), and use backpropagation to adjust every filter a tiny bit. Repeat over the data many times (epochs).",
    ],
    concept: {
      heading: "What you're learning: neural networks, convolution & training",
      body: [
        "A neural network is just layers of simple maths with adjustable numbers called weights. A convolution slides small learnable filters across the image, so the network discovers useful features on its own — that is the big leap beyond KNN, where you had to design the features by hand.",
        "Training loops over the data many times. Each pass measures a loss (how wrong the predictions are) and uses gradient descent and backpropagation to nudge the weights so the loss shrinks. This exact recipe — learned features plus a training loop — is the foundation of modern deep learning.",
      ],
      terms: [
        { term: "Neural network / weights", definition: "Layers of maths whose numbers (weights) are tuned during training." },
        { term: "Convolution / filter", definition: "A small pattern-detector slid across the image to build feature maps." },
        { term: "Feature learning", definition: "The network discovers features itself, instead of you hand-crafting them." },
        { term: "Loss", definition: "A single number measuring how wrong the current predictions are." },
        { term: "Backpropagation & gradient descent", definition: "The method that nudges every weight to make the loss smaller." },
        { term: "Epoch", definition: "One full pass over the training data." },
        { term: "Softmax", definition: "Turns raw scores into probabilities that add up to one." },
      ],
    },
    strengths: [
      "Learns robust features, so glare, blur, angles and new colours hurt it far less.",
      "Still tiny — about 23k weights and ~100 KB — and fast on a CPU.",
      "Generalises to messy, real-world phone photos.",
      "Gives a calibrated ON probability as its confidence.",
    ],
    weaknesses: [
      "Needs a training step and more data than the simpler methods.",
      "Less directly explainable than a hand-written rule.",
      "Still classification only — it says ON/OFF, not where.",
    ],
    inThisLab: [
      "Three convolution blocks plus a global-average-pool head.",
      "Only 23,826 weights (~100 KB), trained entirely on CPU.",
      "Validation 0.712; benchmark ≈ 72% with the fewest false-ON errors of any method.",
    ],
  },

  yolo: {
    id: "yolo",
    tagline: "Find every LED in a photo and read each one's state in a single pass.",
    analogy: {
      title: "A spotter that circles and labels everything",
      body: "Every earlier model answers one question about one crop: on or off? YOLO looks at the whole photo at once and draws a box around each LED while writing its state beside it — like a spotter circling every light on a rack and noting on or off for each.",
    },
    howItWorks: [
      "Split the image into a grid and, in a single network pass, predict candidate boxes all over it at once — that is the 'You Only Look Once' idea that makes it fast.",
      "For every candidate box, predict where it is, how confident the box is, and its class: LED on or LED off.",
      "Remove overlapping duplicate boxes so each real LED is reported once (non-max suppression).",
      "Return a list of boxes, each with a state and a confidence.",
      "Training uses transfer learning: start from a network already trained on millions of images, then fine-tune it on our labelled LEDs.",
    ],
    concept: {
      heading: "What you're learning: object detection & transfer learning",
      body: [
        "Classification tells you what is in a crop; object detection also tells you where, by predicting bounding boxes. YOLO does detection and classification together in one quick pass over the image.",
        "Because detectors are expensive to train from scratch, we lean on transfer learning — reusing a pre-trained network and fine-tuning it on our own data. We fine-tune both nano and the larger s variant to show the classic speed-versus-accuracy trade-off.",
      ],
      terms: [
        { term: "Object detection", definition: "Finding where objects are, not just whether one is present." },
        { term: "Bounding box", definition: "A rectangle that locates an object in the image." },
        { term: "Transfer learning / fine-tuning", definition: "Reusing a pre-trained model and adapting it to a new, smaller task." },
        { term: "Non-max suppression", definition: "Removing duplicate, overlapping boxes so each object is reported once." },
        { term: "Model size (nano vs s)", definition: "A bigger model is usually more accurate but slower to run." },
      ],
    },
    strengths: [
      "Finds and reads many LEDs in one shot.",
      "Returns location, not just a yes/no.",
      "The only sensible option when you must know which LED failed.",
    ],
    weaknesses: [
      "The most complex method to build and run.",
      "Needs boxed labels and a GPU to train well.",
      "Heavier at inference than the other detectors.",
    ],
    inThisLab: [
      "Fine-tuned from a pre-trained YOLOv8-nano checkpoint — a quick CPU run on a capped subset of the train split.",
      "Trained on a single-LED labelled subset, with distractor scenes as negatives.",
      "A detection→state adapter lets it score on the same shared benchmark.",
      "The result shows the trade-off cleanly: almost no false alarms (it must actually localise a lit LED), but this short run leaves recall below the classifiers — a longer GPU run would close that gap.",
    ],
  },

  yolo_s: {
    id: "yolo_s",
    tagline: "The same YOLO detector, one size up — more capacity, a higher runtime cost.",
    analogy: {
      title: "A sharper pair of eyes that takes a moment longer",
      body: "YOLOv8-s is the bigger sibling of the nano model. It has more layers and filters, so it can pick up on subtler patterns and gets more detections right — but each image takes a little longer to process. Trained alongside nano on identical data, it shows exactly what that extra size buys you.",
    },
    howItWorks: [
      "It works exactly like YOLOv8-nano: split the image, predict boxes everywhere in one pass, classify each as led on / led off, then drop duplicates.",
      "The difference is scale — 's' has more parameters than 'n', so it has more capacity to model hard cases (glare, small or partly hidden LEDs).",
      "More parameters mean more computation per image, so it is slower and heavier to run than nano.",
      "Same transfer-learning recipe: start from a pre-trained YOLOv8-s and fine-tune it on our labelled LEDs.",
    ],
    concept: {
      heading: "What you're learning: the model-size trade-off",
      body: [
        "A core lesson in deep learning is that bigger models are usually more accurate but slower and more expensive. There is rarely a free lunch — you trade compute for quality.",
        "We trained nano and s on identical data and scored them on the identical benchmark, which pins the trade-off down concretely: 's' recovers meaningfully more LEDs (85 fewer misses here) for roughly double the per-image latency. That evidence — not a hunch — is how you pick the right size for a real deployment.",
      ],
      terms: [
        { term: "Model capacity", definition: "How much a network can learn, roughly set by its number of parameters." },
        { term: "Parameters", definition: "The learnable weights; more of them means more capacity but more compute." },
        { term: "Latency", definition: "Time to process one image — it grows with model size." },
        { term: "Accuracy–latency trade-off", definition: "The usual deep-learning tension: bigger is often better but slower." },
      ],
    },
    strengths: [
      "Typically more accurate than nano, especially on hard or cluttered scenes.",
      "Still finds and localises every LED in one pass.",
      "Same training and data pipeline as nano — easy to compare head-to-head.",
    ],
    weaknesses: [
      "Slower and heavier than nano at inference.",
      "Needs more GPU memory to train.",
      "The accuracy gain may not justify the cost for simple scenes.",
    ],
    inThisLab: [
      "Fine-tuned from a pre-trained YOLOv8-s checkpoint on the same capped single-LED subset as nano — a 15-epoch CPU run (~3.5 hours on a laptop CPU, no GPU).",
      "11.1M parameters / 28.4 GFLOPs — roughly 3× the size of nano, scored on the identical 3,000-image test split.",
      "Benchmark ≈ 71% accuracy and F1 0.59: it beats nano (68%, F1 0.54) with 85 fewer missed LEDs, at ~71 ms/image versus nano's ~34 ms.",
      "Like nano it keeps false alarms very low (27): it only reports ON when it actually localises a lit LED.",
    ],
  },
};
