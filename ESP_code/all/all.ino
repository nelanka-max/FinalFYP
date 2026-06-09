#include <ESP32Servo.h>

// --- 1. Pin Definitions (Mapped to ESP32 Dev Kit V1 Layout) ---
const int mainStepPin = 19;   
const int mainDirPin = 21;    
const int carriageStepPin = 25; 
const int carriageDirPin = 26;  
const int servoPin = 5;       
Servo grabberServo; 

const int greenLedPin = 14;     
const int redLedPin = 12;       
const int estopButtonPin = 18;  
const int buzzerPin = 23;       

// --- 2. Calibration Variables ---
const int mainStepDelay = 3000; 
const int carriageStepDelay = 2000; 
const unsigned long carriageTravelTime = 2200; 

int openAngle = 110;  
int closeAngle = 0;   

// --- 3. Safety State Machine Definitions ---
enum SystemState {
  STATE_NORMAL,
  STATE_ESTOPPED,       // Hardware button was pressed, awaiting "RESET" command
  STATE_AWAITING_RUN    // "RESET" entered, carriage homed, waiting for 'R' to resume production
};

volatile SystemState currentSystemState = STATE_NORMAL;
volatile bool isMainBeltRunning = false; 
volatile bool wasInterruptedMidSequence = false; 

TaskHandle_t TaskMainBelt_Handle;
TaskHandle_t TaskSequence_Handle;

String inputBuffer = "";

// --- 4. Hardware Interrupt Routine for E-STOP ---
void IRAM_ATTR handleEmergencyStop() {
  currentSystemState = STATE_ESTOPPED; // Interlock system state immediately
  isMainBeltRunning = false;
  
  // Cut step signals instantly to freeze motor movement
  digitalWrite(mainStepPin, LOW);
  digitalWrite(carriageStepPin, LOW);
}

void setup() {
  Serial.begin(115200); 
  inputBuffer.reserve(32); 
  
  pinMode(mainStepPin, OUTPUT); 
  pinMode(mainDirPin, OUTPUT);   
  pinMode(carriageStepPin, OUTPUT); 
  pinMode(carriageDirPin, OUTPUT);   
  pinMode(greenLedPin, OUTPUT);
  pinMode(redLedPin, OUTPUT);
  pinMode(buzzerPin, OUTPUT); 
  
  pinMode(estopButtonPin, INPUT_PULLUP); 
  attachInterrupt(digitalPinToInterrupt(estopButtonPin), handleEmergencyStop, FALLING);

  digitalWrite(mainDirPin, HIGH); 
  
  ESP32PWM::allocateTimer(0); 
  grabberServo.setPeriodHertz(50); 
  grabberServo.attach(servoPin, 500, 2400); 
  grabberServo.write(openAngle); 
  
  Serial.println("Rathna Polysacks Dual-Axis System Ready.");
  Serial.println("Commands: 'R' to run, 'S' to stop, 'D'/'G' to sort.");
  Serial.println("Safety Protocol: If E-Stop trips, type 'RESET' to recover mechanical arm.");

  xTaskCreatePinnedToCore(TaskMainBelt, "MainBeltTask", 2048, NULL, 1, &TaskMainBelt_Handle, 0);
  xTaskCreatePinnedToCore(TaskSequence, "SequenceTask", 4096, NULL, 2, &TaskSequence_Handle, 1);
}

void loop() {
  if (currentSystemState == STATE_ESTOPPED) {
    Serial.println("STATUS:ESTOPPED");
  } else if (currentSystemState == STATE_AWAITING_RUN) {
    Serial.println("STATUS:AWAITING_RUN");
  } else {
    Serial.println("STATUS:NORMAL");
  }
  delay(1000); 
}

// --- TASK 1: MAIN CONVEYOR BELT CONTROL ---
void TaskMainBelt(void *pvParameters) {
  int watchdogCounter = 0; 
  
  for (;;) {
    if (isMainBeltRunning && (currentSystemState == STATE_NORMAL)) { 
      digitalWrite(greenLedPin, HIGH);
      digitalWrite(redLedPin, LOW);
      digitalWrite(buzzerPin, LOW); 

      digitalWrite(mainStepPin, HIGH); 
      delayMicroseconds(mainStepDelay); 
      digitalWrite(mainStepPin, LOW); 
      delayMicroseconds(mainStepDelay); 
      
      watchdogCounter++;
      if (watchdogCounter >= 200) {
        vTaskDelay(1); 
        watchdogCounter = 0; 
      }
    } else {
      if (currentSystemState == STATE_ESTOPPED) {
        digitalWrite(greenLedPin, LOW);
        bool alertState = !digitalRead(redLedPin);
        digitalWrite(redLedPin, alertState);
        digitalWrite(buzzerPin, alertState); 
        vTaskDelay(pdMS_TO_TICKS(150)); 
      } else {
        digitalWrite(greenLedPin, LOW);
        digitalWrite(redLedPin, HIGH);
        digitalWrite(buzzerPin, LOW);
        vTaskDelay(pdMS_TO_TICKS(10)); 
      }
    }
  }
}

// --- TASK 2: SEQUENCER AND NON-BLOCKING SERIAL COMM ---
void TaskSequence(void *pvParameters) {
  for (;;) {
    while (Serial.available() > 0) {
      char c = Serial.read();
      if (c == '\n' || c == '\r') {
        inputBuffer.trim();
        if (inputBuffer.length() > 0) {
          processCommand(inputBuffer);
          inputBuffer = ""; 
        }
      } else {
        inputBuffer += c;
      }
    }
    vTaskDelay(pdMS_TO_TICKS(10)); 
  }
}

// Separate Command Processor with State Gatekeeping
void processCommand(String input) {
  
  // 1. GATEWAY: If E-stopped, reject everything except the word "RESET"
  if (currentSystemState == STATE_ESTOPPED) {
    if (input.equalsIgnoreCase("RESET")) {
      Serial.println("VALID RESET COMMAND RECEIVED. Initiating Physical Recovery...");
      
      // Temporarily bypass state block to allow manual recovery motor steps
      currentSystemState = STATE_AWAITING_RUN;

      if (wasInterruptedMidSequence) {
        // --- FIXED RECOVERY FLOW ---
        // Notice: Jaws are NOT opened here. They maintain their current grip state.
        
        Serial.println("Recovery: Returning carriage to baseline home station while holding bag...");
        digitalWrite(carriageDirPin, HIGH); // BACKWARD
        
        unsigned long startRecoveryTime = millis();
        // Drive steps back manually to clear space completely (full baseline time + buffer)
        while (millis() - startRecoveryTime < (carriageTravelTime + 300)) {
          digitalWrite(carriageStepPin, HIGH);
          delayMicroseconds(carriageStepDelay);
          digitalWrite(carriageStepPin, LOW);
          delayMicroseconds(carriageStepDelay);
        }
        
        // Carriage has reached home station safely over defect line, now drop the bag
        Serial.println("Recovery: Reached home station. Opening grabber jaws to release bag...");
        grabberServo.write(openAngle); 
        vTaskDelay(pdMS_TO_TICKS(600)); // Give mechanical jaws time to fully swing open
        
        wasInterruptedMidSequence = false;
      } else {
        // If it was stopped but not mid-sequence, just make sure jaws are open at home base
        grabberServo.write(openAngle);
      }
      
      Serial.println("System Unlocked & Ready. Send 'R' to resume conveyor belt operations.");
    } else {
      Serial.println("ERROR: System is Locked in E-STOP state. Type 'RESET' to unlock.");
    }
    return; 
  }

  // 2. RUN COMMAND ('R')
  if (input.equalsIgnoreCase("R")) {
    if (currentSystemState == STATE_AWAITING_RUN) {
      currentSystemState = STATE_NORMAL;
      Serial.println("Safety Interlock cleared successfully.");
    }
    Serial.println("Main Belt: RUNNING --->"); 
    isMainBeltRunning = true; 
  } 
  
  // 3. STOP COMMAND ('S')
  else if (input.equalsIgnoreCase("S")) {
    Serial.println("Main Belt: STOPPED [X]"); 
    isMainBeltRunning = false; 
  }
  
  // 4. AUTOMATION SEQUENCE TARGET ('G' or 'D')
  else if (input.equalsIgnoreCase("G") || input.equalsIgnoreCase("D")) {
    if (currentSystemState != STATE_NORMAL) {
      Serial.println("Execution Denied: Clear faults and run the conveyor belt first.");
      return;
    }
    
    Serial.println("CRITICAL DETECT: Running Extraction Routine..."); 
    wasInterruptedMidSequence = true; 

    if (checkEmergencyDelay(5600)) return; 
    
    Serial.println("Halting Main Conveyor Belt.");
    isMainBeltRunning = false;
    if (checkEmergencyDelay(300)) return; 
    
    grabberServo.write(openAngle); 
    if (checkEmergencyDelay(200)) return; 
    
    Serial.println("Carriage Extending Forward..."); 
    digitalWrite(carriageDirPin, LOW); 
    moveCarriageForTime(carriageTravelTime + 50); 
    if (currentSystemState == STATE_ESTOPPED) return;
    
    Serial.println("Actuating Grabber Jaws (Close)..."); 
    grabberServo.write(closeAngle); 
    if (checkEmergencyDelay(1000)) return; 
    
    Serial.println("Carriage Retracting Backward..."); 
    digitalWrite(carriageDirPin, HIGH); 
    moveCarriageForTime(carriageTravelTime + 100); 
    if (currentSystemState == STATE_ESTOPPED) return;
    
    Serial.println("Actuating Grabber Jaws (Open)..."); 
    grabberServo.write(openAngle); 
    if (checkEmergencyDelay(500)) return; 
    
    wasInterruptedMidSequence = false; 
    
    Serial.println("Extraction Finished. Line Resuming."); 
    isMainBeltRunning = true;
    Serial.println("-------------------------------------"); 
  }
  
  // 5. MANUAL OVERRIDES
  else if (input.equalsIgnoreCase("O")) {
    Serial.println("Opening Grabber..."); 
    grabberServo.write(openAngle); 
  } 
  else if (input.equalsIgnoreCase("C")) {
    Serial.println("Closing Grabber..."); 
    grabberServo.write(closeAngle); 
  } 
  else {
    int targetAngle = input.toInt(); 
    if (targetAngle >= 0 && targetAngle <= 180 && (input != "0" && targetAngle != 0 || input == "0")) { 
      grabberServo.write(targetAngle); 
    }
  }
}

// --- Time-Based Carriage Driver Helper Function ---
void moveCarriageForTime(unsigned long durationMs) {
  unsigned long startTime = millis(); 
  while ((millis() - startTime < durationMs) && (currentSystemState == STATE_NORMAL)) { 
    digitalWrite(carriageStepPin, HIGH); 
    delayMicroseconds(carriageStepDelay); 
    digitalWrite(carriageStepPin, LOW); 
    delayMicroseconds(carriageStepDelay); 
  }
}

// Helper to safely break long vTaskDelays if E-Stop button is hit
bool checkEmergencyDelay(unsigned long ms) {
  unsigned long chunks = ms / 50;
  for (unsigned long i = 0; i < chunks; i++) {
    if (currentSystemState == STATE_ESTOPPED) return true;
    vTaskDelay(pdMS_TO_TICKS(50));
  }
  return (currentSystemState == STATE_ESTOPPED);
}