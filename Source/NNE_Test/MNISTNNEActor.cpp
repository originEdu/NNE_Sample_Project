// Fill out your copyright notice in the Description page of Project Settings.


#include "MNISTNNEActor.h"

#include "NNE.h"
#include "NNERuntimeCPU.h"
#include "NNEModelData.h"
#include "NNETypes.h"
#include "NNERuntimeRunSync.h"

// Sets default values
AMNISTNNEActor::AMNISTNNEActor()
{
 	// Set this actor to call Tick() every frame.  You can turn this off to improve performance if you don't need it.
	PrimaryActorTick.bCanEverTick = false;

}

bool AMNISTNNEActor::PredictFrom28x28(const TArray<float>& InPixels, int32& OutDigit, float& OutScore)
{
	OutDigit = -1;
	OutScore = 0.0f;

	if (!MNISTModel)
	{
		UE_LOG(LogTemp, Error, TEXT("MNISTModel is null. Assign model asset in editor."));
		return false;
	}

	if (InPixels.Num() != 28 * 28)
	{
		UE_LOG(LogTemp, Error, TEXT("Input pixel count must be 784. Current = %d"), InPixels.Num());
		return false;
	}

	TWeakInterfacePtr<INNERuntimeCPU> Runtime =
		UE::NNE::GetRuntime<INNERuntimeCPU>(FString(TEXT("NNERuntimeORTCpu")));

	if (!Runtime.IsValid())
	{
		UE_LOG(LogTemp, Error, TEXT("NNERuntimeORTCpu. check Plugin."));
		return false;
	}

	TSharedPtr<UE::NNE::IModelCPU> Model = Runtime->CreateModelCPU(MNISTModel);
	if (!Model.IsValid())
	{
		UE_LOG(LogTemp, Error, TEXT("CreateModelCPU failed"));
		return false;
	}

	TSharedPtr<UE::NNE::IModelInstanceCPU> ModelInstance = Model->CreateModelInstanceCPU();
	if (!ModelInstance.IsValid())
	{
		UE_LOG(LogTemp, Error, TEXT("CreateModelInstanceCPU failed"));
		return false;
	}

	TArray<uint32> Dims = { 1, 1, 28, 28 };
	TArray<UE::NNE::FTensorShape> InputShapes;
	InputShapes.Add(UE::NNE::FTensorShape::Make(Dims));

	const auto ShapeStatus = ModelInstance->SetInputTensorShapes(InputShapes);
	UE_LOG(LogTemp, Log, TEXT("SetInputTensorShapes status = %d"), (int32)ShapeStatus);

	TArray<float> InputData = InPixels;

	TArray<float> OutputData;
	OutputData.Init(0.0f, 10);

	TArray<UE::NNE::FTensorBindingCPU> Inputs;
	Inputs.SetNum(1);
	Inputs[0].Data = InputData.GetData();
	Inputs[0].SizeInBytes = (uint64)(InputData.Num() * sizeof(float));

	TArray<UE::NNE::FTensorBindingCPU> Outputs;
	Outputs.SetNum(1);
	Outputs[0].Data = OutputData.GetData();
	Outputs[0].SizeInBytes = (uint64)(OutputData.Num() * sizeof(float));

	const auto RunStatus = ModelInstance->RunSync(Inputs, Outputs);
	UE_LOG(LogTemp, Log, TEXT("RunSync status = %d"), (int32)RunStatus);

	int32 PredDigit = 0;
	float Best = OutputData[0];

	FString ScoreStr;
	for (int32 i = 0; i < OutputData.Num(); ++i)
	{
		ScoreStr += FString::Printf(TEXT("[%d]=%.4f "), i, OutputData[i]);
		if (OutputData[i] > Best)
		{
			Best = OutputData[i];
			PredDigit = i;
		}
	}

	UE_LOG(LogTemp, Log, TEXT("MNIST Scores: %s"), *ScoreStr);
	UE_LOG(LogTemp, Warning, TEXT("Predicted Digit = %d (score=%.4f)"), PredDigit, Best);

	OutDigit = PredDigit;
	OutScore = Best;

	return true;
}

void AMNISTNNEActor::RunDebugTest()
{
	TArray<float> InputData;
	InputData.Init(0.0f, 28 * 28);

	auto SetPixel = [&](int32 X, int32 Y, float V)
		{
			if (X >= 0 && X < 28 && Y >= 0 && Y < 28)
			{
				InputData[Y * 28 + X] = V;
			}
		};

	for (int32 y = 6; y < 22; ++y)
	{
		SetPixel(14, y, 1.0f);
	}

	int32 Digit = -1;
	float Score = 0.0f;
	PredictFrom28x28(InputData, Digit, Score);
}

// Called when the game starts or when spawned
void AMNISTNNEActor::BeginPlay()
{
	Super::BeginPlay();

	RunDebugTest();
}

